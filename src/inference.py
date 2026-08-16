"""
Phase 4: Deterministic riven price inference.

Uses model_formula.py (pure-Python XGBoost reimplementation) for
zero-dependency inference. Falls back to xgboost if formula unavailable.

Trash floor uses a simple heuristic: per-type default + stat bonus,
no API calls needed.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from features import engineer_features, get_stat_bonus, is_hard_kill_neg
from trash_cache import get_trash_floor as _cached_trash

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
CONFIG_PATH = DATA_DIR / "feature_config.json"

# Weapons where 2p1n is viable (median 2p1n price > 500p in training data).
_2P1N_VIABLE_WEAPONS = {
    "deth_machine_rifle", "vermisplicer", "paris", "grimoire",
    "perigale", "kompressa", "broken_war", "magistar", "torid",
    "sobek", "zenith", "verglas", "stug", "ceramic_dagger",
    "boar", "furis", "nukor", "ocucor", "latron", "glaive",
    "dual_toxocyst", "burston", "lex", "ogris", "phantasma",
    "tiberon", "acceltra", "dual_ichor", "angstrum", "miter",
    "okina", "sybaris", "catabolyst", "hek", "strun",
    "kuva_seer", "tenora", "corinth", "cernos", "spirex",
}


def _get_trash_floor(weapon: str, stat_bonus: int) -> int:
    """Trash floor from cache (API with online-only filter), fallback heuristic."""
    try:
        floor, _ = _cached_trash(weapon)
        return floor + stat_bonus
    except Exception:
        # Fallback if cache/API fails entirely
        _FALLBACK = {"rifle": 15, "shotgun": 20, "pistol": 15, "melee": 20}
        return _FALLBACK.get("rifle", 15) + stat_bonus


def _compute_grade_multiplier(
    weapon: str,
    pos_entries: List[dict],
    neg_entry: Optional[dict],
    rolls: int = 0,
    rank: int = 8,
) -> float:
    """Compute a price multiplier based on grade thresholds.

    Middle grades (C+ through A) are neutral (×1.0) — they don't
    differentiate price. Only extremes matter:

    - Triple A (all 3 positives ≥ A-): ×1.30 boost
    - Quad A (triple A + neg ≥ A-): additional ×1.15 (≈ ×1.50 total)
    - Each positive C- or worse (< −3.5): ×0.82 penalty (stacks)
    - Negative C- or worse: ×0.90 penalty (milder than positives)

    Stats with positive_weight=0 (dead stats: SD, zoom, impact, etc.)
    are excluded — an A-grade dead stat doesn't make the riven better,
    and a C- dead stat doesn't make it worse.
    """
    from grading import GradeCalculator
    from features import _get_stat_weights

    calc = GradeCalculator()

    attrs = []
    for e in pos_entries:
        if e.get("api_name"):
            attrs.append({
                "url_name": e["api_name"],
                "value": e.get("value", 0) or 0,
                "positive": True,
            })
    if neg_entry and neg_entry.get("api_name"):
        attrs.append({
            "url_name": neg_entry["api_name"],
            "value": neg_entry.get("value", 0) or 0,
            "positive": False,
        })

    auction = {
        "item": {
            "weapon_url_name": weapon,
            "attributes": attrs,
            "mod_rank": rank,
        }
    }

    try:
        grades = calc.calculate_grades(auction)
    except KeyError:
        return 1.0

    pos_grades = [g for g in grades if g.get("positive")]
    neg_grades = [g for g in grades if not g.get("positive")]

    if not pos_grades:
        return 1.0

    # ── Filter out dead stats (positive_weight=0) ──
    stat_weights = _get_stat_weights()

    def _is_live(grade: dict) -> bool:
        """A stat is 'live' if it has positive_weight > 0 — it actually matters."""
        stat_name = grade.get("url_name", "")
        if not stat_name:
            return True  # unknown stat, assume live (conservative)
        w = stat_weights.get(stat_name, {})
        return w.get("positive_weight", 0) > 0

    live_pos = [g for g in pos_grades if _is_live(g)]

    mult = 1.0

    # ── Triple A: 3+ live positives all A- or better ──
    # If the riven has < 3 live positives, triple-A is impossible.
    if len(live_pos) >= 3:
        live_pcts = [g.get("grade_pct") for g in live_pos
                     if g.get("grade_pct") is not None]
        if len(live_pcts) >= 3 and all(p >= 3.5 for p in live_pcts):
            mult *= 1.30
            # Quad A: negative is also A- or better
            if neg_grades:
                neg_pct = neg_grades[0].get("grade_pct")
                if neg_pct is not None and neg_pct >= 3.5:
                    mult *= 1.15

    # ── Bad positives: C- or worse, live stats only ──
    n_bad = sum(1 for g in live_pos
                if g.get("grade_pct") is not None and g["grade_pct"] < -3.5)
    if n_bad > 0:
        mult *= max(0.40, 1.0 - 0.18 * n_bad)

    # ── Bad negative: C- or worse, milder penalty ──
    if neg_grades:
        neg_pct = neg_grades[0].get("grade_pct")
        if neg_pct is not None and neg_pct < -3.5:
            mult *= 0.90

    return round(mult, 4)


class PricePredictor:
    """Loads model formula and predicts riven prices."""

    def __init__(self):
        with open(CONFIG_PATH, "r") as f:
            self.config = json.load(f)

        self.category_mappings = self.config.get("category_mappings", {})
        self.numeric_features = self.config.get("numeric_features", [])
        self.categorical_features = self.config.get("categorical_features", [])
        self.feature_order = self.numeric_features + self.categorical_features
        self._feat_to_idx = {f: i for i, f in enumerate(self.feature_order)}

        # Try to load pure-Python formula first, fall back to xgboost
        self._formula = None
        self._xgb_model = None
        self._base_score = 0.0

        try:
            from model_formula import (
                predict_log_price as _formula_predict,
                FEATURE_ORDER,
                NUMERIC_FEATURES,
                BASE_SCORE,
                LOG_RMSE,
            )
            self._formula = _formula_predict
            self._formula_feature_order = FEATURE_ORDER
            self._base_score = BASE_SCORE
            self._log_rmse = LOG_RMSE
            print(f"Inference: using pure-Python formula ({len(FEATURE_ORDER)} features, RMSE={LOG_RMSE:.4f})")
        except ImportError:
            print("model_formula.py not found, falling back to xgboost")
            import xgboost as xgb
            MODEL_PATH = DATA_DIR / "model.json"
            if MODEL_PATH.exists():
                self._xgb_model = xgb.Booster()
                self._xgb_model.load_model(str(MODEL_PATH))
                log_rmse = self.config["metrics"]["best_rmse_log"]
                self._log_rmse = log_rmse
                print(f"Inference: using xgboost (fallback, RMSE={log_rmse:.4f})")
            else:
                raise FileNotFoundError(
                    "Neither model_formula.py nor model.json found. "
                    "Run model_export.py first."
                )

    def predict(
        self,
        weapon: str,
        pos_entries: List[dict],
        neg_entry: Optional[dict],
        rolls: int = 0,
        rank: int = 8,
    ) -> dict:
        """Predict price for a single riven.

        Args:
            weapon: API weapon_url_name (e.g. "torid", "okina")
            pos_entries: List of {api_name, value} dicts from resolve_stats()
            neg_entry: {api_name, value} or None
            rolls: Roll count (0 = unrolled)
            rank: Mod rank (0-8)

        Returns:
            {price, log_price, confidence_low, confidence_high, via}
        """
        # ── Market rules ────────────────────────────────────────────────────
        n_pos = len([e for e in pos_entries if e.get("api_name")])
        has_neg = bool(neg_entry and neg_entry.get("api_name"))

        # Compute features
        feat = engineer_features(weapon, pos_entries, neg_entry, rolls, rank)
        stat_bonus = get_stat_bonus(weapon, pos_entries)
        floor = _get_trash_floor(weapon, stat_bonus)

        # 2p0n / 3p0n → no neg = no real value. Floor only.
        if not has_neg:
            price = floor
            return {
                "price": price,
                "log_price": round(math.log1p(price), 4),
                "confidence_low": floor,
                "confidence_high": price + 30,
                "via": f"{n_pos}p0n_trash_floor",
            }

        # 2p1n → model only for viable weapons, else floor
        if n_pos == 2 and has_neg:
            if weapon.lower() not in _2P1N_VIABLE_WEAPONS:
                price = floor
                return {
                    "price": price,
                    "log_price": round(math.log1p(price), 4),
                    "confidence_low": floor,
                    "confidence_high": price + 50,
                    "via": "2p1n_trash_floor",
                }
            # Viable 2p1n → fall through to model

        # ── Hard kill negatives → forced trash floor ──────────────────────
        # Any negative with weight >= 10 in stat_weights.json kills the riven
        # unless the weapon has a specific exception (e.g. Felarx -cc).
        if has_neg and neg_entry and is_hard_kill_neg(weapon, neg_entry.get("api_name", "")):
            price = floor
            return {
                "price": price,
                "log_price": round(math.log1p(price), 4),
                "confidence_low": floor,
                "confidence_high": price + 50,
                "via": "kill_neg",
            }

        # ── Model inference ─────────────────────────────────────────────────
        log_price = self._predict_log_price(feat, weapon, n_pos, has_neg)
        model_price = max(1, round(math.expm1(log_price)))

        # ── Grade-based adjustment ──────────────────────────────────────────
        grade_mult = _compute_grade_multiplier(weapon, pos_entries, neg_entry,
                                               rolls=rolls, rank=rank)
        if grade_mult != 1.0:
            model_price = max(1, round(model_price * grade_mult))

        # ── Floor: model can't go below heuristic trash + stat bonus ────────
        price = max(model_price, floor)
        if price != model_price:
            via = "trash_floor"
        elif grade_mult != 1.0:
            via = "model_graded"
        else:
            via = "model"

        low = max(1, math.expm1(log_price - self._log_rmse))
        high = math.expm1(log_price + self._log_rmse)

        # Trash floor is absolute — the range can't dip below it
        low = max(low, floor)

        return {
            "price": round(price),
            "log_price": round(log_price, 4),
            "confidence_low": round(low),
            "confidence_high": round(high),
            "via": via,
        }

    def _predict_log_price(self, feat: dict, weapon: str, n_pos: int, has_neg: bool) -> float:
        """Run model inference to get log1p(price)."""
        if self._formula is not None:
            vec = self._build_formula_vector(feat, weapon, n_pos, has_neg)
            return self._formula(vec)

        # XGBoost fallback
        vec = self._build_feature_vector(feat, weapon, n_pos, has_neg)
        import numpy as np
        import xgboost as xgb
        X = np.array([vec])
        dmat = xgb.DMatrix(X, feature_names=self.feature_order, enable_categorical=True)
        return float(self._xgb_model.predict(dmat)[0])

    def _build_formula_vector(self, feat: dict, weapon: str, n_pos: int, has_neg: bool) -> list:
        """Build feature vector matching model_formula's FEATURE_ORDER."""
        vec = [0.0] * len(self._formula_feature_order)

        for i, fname in enumerate(self._formula_feature_order):
            if fname in self.numeric_features:
                val = feat.get(fname)
                vec[i] = float(val) if val is not None else float("nan")
            elif fname == "pattern":
                raw = f"{n_pos}p{1 if has_neg else 0}n"
                vec[i] = float(self._encode_category("pattern", raw))
            elif fname == "weapon":
                vec[i] = float(self._encode_category("weapon", weapon))
            elif fname == "weapon_type":
                raw = feat.get("weapon_type", "?")
                vec[i] = float(self._encode_category("weapon_type", str(raw)))

        return vec

    def _build_feature_vector(self, feat: dict, weapon: str, n_pos: int, has_neg: bool) -> list:
        """Build ordered feature vector matching training-time feature order (XGBoost fallback)."""
        vec = [0.0] * len(self.feature_order)

        for i, fname in enumerate(self.feature_order):
            if fname in self.numeric_features:
                val = feat.get(fname)
                vec[i] = float(val) if val is not None else float("nan")
            elif fname == "pattern":
                raw = f"{n_pos}p{1 if has_neg else 0}n"
                vec[i] = float(self._encode_category("pattern", raw))
            elif fname == "weapon":
                vec[i] = float(self._encode_category("weapon", weapon))
            elif fname == "weapon_type":
                raw = feat.get("weapon_type", "?")
                vec[i] = float(self._encode_category("weapon_type", str(raw)))

        return vec

    def _encode_category(self, feature: str, value: str) -> int:
        """Encode a categorical value using the training-time mapping.

        For weapon features, tries variant fallback before giving up:
        strips Prime/Vandal/Wraith/Kuva/Tenet suffixes/prefixes and
        falls back to the base weapon encoding, since most variants
        don't have their own model code.
        """
        mapping = self.category_mappings.get(feature, {})
        if value in mapping:
            return mapping[value]

        if feature == "weapon":
            # Try snake_case normalization
            snake = value.strip().lower().replace(" ", "_").replace("-", "_")
            if snake in mapping:
                return mapping[snake]

            # Strip variant suffixes (Prime, Vandal, Wraith)
            for suffix in ("_prime", "_vandal", "_wraith"):
                if snake.endswith(suffix):
                    base = snake[:-len(suffix)]
                    if base in mapping:
                        return mapping[base]

            # Strip variant prefixes (Kuva, Tenet, Coda)
            for prefix in ("kuva_", "tenet_", "coda_"):
                if snake.startswith(prefix):
                    base = snake[len(prefix):]
                    if base in mapping:
                        return mapping[base]

        # Unknown: use a stable code outside training range.
        # XGBoost follows the default (missing) direction for unseen categories.
        return len(mapping) + hash(f"{feature}:{value}") % 10000


# Module-level singleton
_predictor: Optional[PricePredictor] = None


def predict_price(
    weapon: str,
    pos_entries: List[dict],
    neg_entry: Optional[dict],
    rolls: int = 0,
    rank: int = 8,
) -> dict:
    """Convenience function. See PricePredictor.predict()."""
    global _predictor
    if _predictor is None:
        _predictor = PricePredictor()
    return _predictor.predict(weapon, pos_entries, neg_entry, rolls, rank)

"""
Riven stat grade calculator.

Grades are determined by comparing a riven's attribute values against
the expected base value for that stat, modified by weapon disposition
and the stat-count bonus/malus multiplier.
"""

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
DISPO_FILE = DATA_DIR / "dispo.json"
ALIASES_FILE = DATA_DIR / "stat_aliases.json"

# 2026-10-22 patch: DE flattened every weapon's riven disposition to 1.2.
# underframe.site hardcodes the same default (RIVEN_DEFAULT_DISPOSITION in
# its script.js) and the public export still ships pre-patch per-weapon
# values, so per-weapon dispositions are ignored until they diverge again.
DISPOSITIONS_FLATTENED = True
RIVEN_DISPOSITION = 1.2

# ── Grade ranges: (letter, lower_bound, upper_bound) ─────────────────────────
GRADE_RANGES: List[Tuple[str, float, float]] = [
    ("S", 9.5, math.inf),
    ("A+", 7.5, 9.5),
    ("A", 5.5, 7.5),
    ("A-", 3.5, 5.5),
    ("B+", 1.5, 3.5),
    ("B", -1.5, 1.5),
    ("B-", -3.5, -1.5),
    ("C+", -5.5, -3.5),
    ("C", -7.5, -5.5),
    ("C-", -9.5, -7.5),
    ("F", -math.inf, -9.5),
]

# ── Stats that use additive (1 + bonus) formula ──────────────────────────────
_FACTION_STATS = {
    "damage_vs_corpus", "damage_vs_grineer", "damage_vs_infested",
    "corpus", "grineer", "infested",
    "damage_vs_orokin", "damage_vs_techrot", "damage_vs_scaldra",
    "orokin", "techrot", "scaldra",
}

# ── Bonus/malus multipliers: (pos_count, neg_count) -> (pos_mult, neg_mult) ──
BONUS_MALUS: Dict[Tuple[int, int], Tuple[float, float]] = {
    (2, 0): (0.99, 0.0),
    (2, 1): (1.2375, -0.495),
    (3, 0): (0.75, 0.0),
    (3, 1): (0.9375, -0.75),
}

# ── Weapon type aliases ──────────────────────────────────────────────────────
TYPE_ALIASES: Dict[str, str] = {
    "rifle": "rifle",
    "shotgun": "shotgun",
    "pistol": "pistol",
    "melee": "melee",
    "archgun": "archgun",
    "kitgun": "kitgun",
    "bayonet": "bayonet",
}

# ── API stat name → base value key ───────────────────────────────────────────
API_STAT_TO_BASE: Dict[str, str] = {
    "ammo": "Ammo Maximum",
    "ammo_efficiency": "Ammo Efficiency",
    "ammo_maximum": "Ammo Maximum",
    "attack_speed": "Fire Rate / Attack Speed",
    "base_damage": "Damage / Melee Damage",
    "base_damage_%2F_melee_damage": "Damage / Melee Damage",
    "base_damage_/_melee_damage": "Damage / Melee Damage",
    "blast_damage": "Blast Damage",
    "chance_to_gain_combo_count": "Additional Combo Count Chance",
    "chance_to_gain_extra_combo_count": "Additional Combo Count Chance",
    "chance_to_not_gain_combo_count": "Chance to not gain Combo Count",
    "channeling_damage": "Initial Combo",
    "channeling_efficiency": "Heavy Attack Efficiency",
    "cold": "Cold Damage",
    "cold_damage": "Cold Damage",
    "combo_chance": "Additional Combo Count Chance",
    "combo_duration": "Combo Duration",
    "corpus": "Damage vs. Corpus",
    "corrosive_damage": "Corrosive Damage",
    "crit_chance": "Critical Chance",
    "crit_damage": "Critical Damage",
    "critical_chance": "Critical Chance",
    "critical_chance_on_slide_attack": "Critical Chance for Slide Attack",
    "critical_damage": "Critical Damage",
    "damage_vs_corpus": "Damage vs. Corpus",
    "damage_vs_grineer": "Damage vs. Grineer",
    "damage_vs_infested": "Damage vs. Infested",
    "damage_vs_orokin": "Damage vs. Orokin",
    "damage_vs_scaldra": "Damage vs. Scaldra",
    "damage_vs_techrot": "Damage vs. Techrot",
    "electric": "Electricity Damage",
    "electric_damage": "Electricity Damage",
    "finisher": "Finisher Damage",
    "finisher_damage": "Finisher Damage",
    "fire_rate": "Fire Rate / Attack Speed",
    "fire_rate_%2F_attack_speed": "Fire Rate / Attack Speed",
    "fire_rate_/_attack_speed": "Fire Rate / Attack Speed",
    "gas_damage": "Gas Damage",
    "grineer": "Damage vs. Grineer",
    "heat": "Heat Damage",
    "heat_damage": "Heat Damage",
    "heavy_attack_damage": "Heavy Attack Damage",
    "heavy_attack_efficiency": "Heavy Attack Efficiency",
    "heavy_attack_windup_speed": "Heavy Attack Windup Speed",
    "impact": "Impact Damage",
    "impact_damage": "Impact Damage",
    "infested": "Damage vs. Infested",
    "initial_combo": "Initial Combo",
    "magazine": "Magazine Capacity",
    "magazine_capacity": "Magazine Capacity",
    "magazine_reload_while_holstered": "Magazine Reload While Holstered",
    "magnetic_damage": "Magnetic Damage",
    "melee_damage": "Damage / Melee Damage",
    "multishot": "Multishot",
    "orokin": "Damage vs. Orokin",
    "parry_angle": "Parry Angle",
    "projectile_speed": "Projectile Speed",
    "punch_through": "Punch Through",
    "puncture": "Puncture Damage",
    "puncture_damage": "Puncture Damage",
    "radiation_damage": "Radiation Damage",
    "range": "Range",
    "recoil": "Weapon Recoil",
    "reload": "Reload Speed",
    "reload_speed": "Reload Speed",
    "scaldra": "Damage vs. Scaldra",
    "slam_damage": "Slam Damage",
    "slash": "Slash Damage",
    "slash_damage": "Slash Damage",
    "slide_crit": "Critical Chance for Slide Attack",
    "status": "Status Chance",
    "status_chance": "Status Chance",
    "status_damage": "Status Damage",
    "status_duration": "Status Duration",
    "techrot": "Damage vs. Techrot",
    "toxin": "Toxin Damage",
    "toxin_damage": "Toxin Damage",
    "viral_damage": "Viral Damage",
    "weak_point_critical_chance": "Weak Point Critical Chance",
    "weak_point_damage": "Weak Point Damage",
    "weapon_recoil": "Weapon Recoil",
    "zoom": "Zoom",
}

# ── Base stat values by weapon type ──────────────────────────────────────────
BASE_VALUES: Dict[str, Dict[str, float]] = {
    "Additional Combo Count Chance": {"melee": 58.77},
    "Ammo Efficiency": {
        "rifle": 45.0, "shotgun": 45.0, "pistol": 45.0, "archgun": 45.0,
        "melee": 45.0,
    },
    "Ammo Maximum": {
        "rifle": 49.95, "shotgun": 90.0, "pistol": 90.0, "archgun": 99.9,
    },
    "Blast Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
        "melee": 90.0,
    },
    "Chance to not gain Combo Count": {"melee": 104.85},
    "Cold Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 119.7,
        "melee": 90.0,
    },
    "Combo Duration": {"melee": 8.1},
    "Corrosive Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
        "melee": 90.0,
    },
    "Critical Chance": {
        "rifle": 149.99, "shotgun": 90.0, "pistol": 149.99, "archgun": 99.9,
        "melee": 180.0,
    },
    "Critical Chance for Slide Attack": {"melee": 120.0},
    "Critical Damage": {
        "rifle": 120.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 80.1,
        "melee": 90.0,
    },
    "Damage / Melee Damage": {
        "rifle": 165.0, "shotgun": 164.7, "pistol": 219.6, "archgun": 99.9,
        "melee": 164.7,
    },
    "Damage vs. Corpus": {
        "rifle": 0.45, "shotgun": 0.45, "pistol": 0.45, "archgun": 0.45,
        "melee": 0.45,
    },
    "Damage vs. Grineer": {
        "rifle": 0.45, "shotgun": 0.45, "pistol": 0.45, "archgun": 0.45,
        "melee": 0.45,
    },
    "Damage vs. Infested": {
        "rifle": 0.45, "shotgun": 0.45, "pistol": 0.45, "archgun": 0.45,
        "melee": 0.45,
    },
    "Damage vs. Orokin": {
        "rifle": 0.45, "shotgun": 0.45, "pistol": 0.45, "archgun": 0.45,
        "melee": 0.45,
    },
    "Damage vs. Scaldra": {
        "rifle": 0.45, "shotgun": 0.45, "pistol": 0.45, "archgun": 0.45,
        "melee": 0.45,
    },
    "Damage vs. Techrot": {
        "rifle": 0.45, "shotgun": 0.45, "pistol": 0.45, "archgun": 0.45,
        "melee": 0.45,
    },
    "Electricity Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 119.7,
        "melee": 90.0,
    },
    "Finisher Damage": {"melee": 119.7},
    "Fire Rate / Attack Speed": {
        "rifle": 60.03, "shotgun": 90.0, "pistol": 74.7, "archgun": 60.03,
        "melee": 54.9,
    },
    "Gas Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
        "melee": 90.0,
    },
    "Heavy Attack Damage": {"melee": 119.7},
    "Heavy Attack Efficiency": {"melee": 73.44},
    "Heavy Attack Windup Speed": {"melee": 119.7},
    "Heat Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 119.7,
        "melee": 90.0,
    },
    # Update 45 "Tau" (2026-12-09): riven IPS bonuses x1.5 (archgun x2) -> 180%
    "Impact Damage": {
        "rifle": 180.0, "shotgun": 180.0, "pistol": 180.0, "archgun": 180.0,
        "melee": 180.0,
    },
    "Initial Combo": {"melee": 24.5},
    "Magazine Capacity": {
        "rifle": 50.0, "shotgun": 50.0, "pistol": 50.0, "archgun": 60.3,
    },
    "Magazine Reload While Holstered": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0,
    },
    "Magnetic Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
        "melee": 90.0,
    },
    "Multishot": {
        "rifle": 90.0, "shotgun": 119.7, "pistol": 119.7, "archgun": 60.3,
    },
    "Parry Angle": {"melee": 810.0},
    "Projectile Speed": {"rifle": 90.0, "shotgun": 90.0, "pistol": 90.0},
    "Punch Through": {
        "rifle": 2.7, "shotgun": 2.7, "pistol": 2.7, "archgun": 2.7,
    },
    "Puncture Damage": {
        "rifle": 180.0, "shotgun": 180.0, "pistol": 180.0, "archgun": 180.0,
        "melee": 180.0,
    },
    "Radiation Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
        "melee": 90.0,
    },
    "Range": {"melee": 1.94},
    "Reload Speed": {
        "rifle": 50.0, "shotgun": 50.0, "pistol": 50.0, "archgun": 99.9,
    },
    "Slam Damage": {"melee": 119.7},
    "Slash Damage": {
        "rifle": 180.0, "shotgun": 180.0, "pistol": 180.0, "archgun": 180.0,
        "melee": 180.0,
    },
    "Status Chance": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 60.3,
        "melee": 90.0,
    },
    "Status Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
        "melee": 90.0,
    },
    "Status Duration": {
        "rifle": 99.99, "shotgun": 99.99, "pistol": 99.99, "archgun": 99.99,
        "melee": 99.99,
    },
    "Toxin Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 119.7,
        "melee": 90.0,
    },
    "Viral Damage": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
        "melee": 90.0,
    },
    "Weak Point Critical Chance": {
        "rifle": 247.5, "shotgun": 247.5, "pistol": 247.5, "archgun": 247.5,
        "melee": 247.5,
    },
    "Weak Point Damage": {
        "rifle": 225.0, "shotgun": 225.0, "pistol": 225.0, "archgun": 225.0,
        "melee": 225.0,
    },
    "Weapon Recoil": {
        "rifle": 90.0, "shotgun": 90.0, "pistol": 90.0, "archgun": 90.0,
    },
    "Zoom": {
        "rifle": 59.99, "shotgun": 41.99, "pistol": 80.1, "archgun": 59.99,
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def grade_to_letter(grade_pct: float) -> str:
    """Map a grade percentage to its letter grade."""
    for letter, low, high in GRADE_RANGES:
        if low <= grade_pct < high:
            return letter
    return "?"


def _to_snake(name: str) -> str:
    """Normalize a weapon/variant name to snake_case for dictionary lookup."""
    name = name.strip().lower()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[–/-]", "_", name)
    return name


# ── GradeCalculator ──────────────────────────────────────────────────────────

class GradeCalculator:
    """Calculates riven stat grades using base values, disposition, and bonus malus."""

    def __init__(self, dispo_path: Path | str | None = None,
                 aliases_path: Path | str | None = None):
        if dispo_path is None:
            dispo_path = DISPO_FILE
        if aliases_path is None:
            aliases_path = ALIASES_FILE
        self._dispo_data = self._load_json(dispo_path)
        if DISPOSITIONS_FLATTENED:
            # Overwrite every variant's dispo so the index, kitgun pairing,
            # and riven-variant scoring all agree with the patched value.
            for entry in self._dispo_data.values():
                entry["variants"] = {
                    name: RIVEN_DISPOSITION for name in entry.get("variants", {})
                }
        self._dispo_index: Dict[str, Tuple[str, str, float]] = self._build_index()
        self._stat_aliases: Dict[str, str] = self._load_aliases(aliases_path)

    # ── Loading ──────────────────────────────────────────────────────────────

    @staticmethod
    def _load_json(path) -> dict:
        p = Path(path) if not isinstance(path, Path) else path
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_index(self) -> Dict[str, Tuple[str, str, float]]:
        """Build variant_snake → (family, type, dispo) lookup."""
        index: Dict[str, Tuple[str, str, float]] = {}
        for family_name, entry in self._dispo_data.items():
            weapon_type = entry.get("type", "rifle")
            for variant_name, dispo_str in entry.get("variants", {}).items():
                try:
                    dispo = float(dispo_str)
                except (ValueError, TypeError):
                    dispo = 1.0
                key = _to_snake(variant_name)
                index[key] = (family_name, weapon_type, dispo)

        extra: Dict[str, Tuple[str, str, float]] = {}
        for key, (family, wtype, dispo) in index.items():
            normalised = re.sub(r"_+", "_", key)
            if normalised != key and normalised not in index:
                extra[normalised] = (family, wtype, dispo)
            if key.endswith("_primary"):
                base_key = key[:-len("_primary")]
                if base_key and base_key not in index and base_key not in extra:
                    extra[base_key] = (family, wtype, dispo)
        index.update(extra)

        # Overlay live disposition values from ExportWeapons.json.
        # Skipped while dispositions are flattened — the export lags the
        # patch and would re-introduce stale per-weapon values.
        if not DISPOSITIONS_FLATTENED:
            try:
                try:
                    from dispo_fetcher import get_live_dispositions  # noqa: F811
                except ModuleNotFoundError:
                    from src.dispo_fetcher import get_live_dispositions  # noqa: F811
                live = get_live_dispositions()
                for live_name, live_val in live.items():
                    live_key = _to_snake(live_name)
                    if live_key in index:
                        family, wtype, _old = index[live_key]
                        index[live_key] = (family, wtype, live_val)
            except Exception:
                pass

        return index

    def _load_aliases(self, path) -> Dict[str, str]:
        p = Path(path) if not isinstance(path, Path) else path
        if not p.exists():
            return {}
        raw = self._load_json(p)
        flattened: Dict[str, str] = {}
        for canonical, aliases in raw.items():
            for alias in aliases:
                flattened[alias.lower()] = canonical
        return flattened

    def resolve_stat(self, name: str) -> str:
        """Resolve a stat name through API_STAT_TO_BASE, then stat_aliases.json."""
        if not name:
            return name
        if name in API_STAT_TO_BASE:
            return name
        if name.lower() in API_STAT_TO_BASE:
            return name.lower()
        return self._stat_aliases.get(name.lower(), name)

    # ── Rank scaling ────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_for_rank(raw_value: float, mod_rank: int) -> float:
        """Scale a riven stat value to its rank-8 equivalent."""
        if mod_rank == 8 or mod_rank < 0 or mod_rank > 8:
            return raw_value
        return raw_value * 9.0 / (mod_rank + 1)

    # ── Public API ──────────────────────────────────────────────────────────

    def get_weapon_info(self, weapon_url_name: str) -> List[Tuple[str, float]]:
        """Return [(weapon_type, disposition)] for a weapon variant.

        Usually single-element. Kitguns return (rifle, primary_dispo) and
        (pistol, secondary_dispo). Bayonets disambiguate melee vs rifle."""
        key = _to_snake(weapon_url_name)
        if key not in self._dispo_index:
            raise KeyError(
                f"Weapon '{weapon_url_name}' not found in dispo.json. "
                f"Add it to dispo.json to enable grade calculation."
            )
        family, weapon_type, dispo = self._dispo_index[key]

        if weapon_type == "kitgun":
            family_entry = self._dispo_data.get(family, {})
            all_variants = family_entry.get("variants", {})
            primary_dispo = None
            secondary_dispo = None
            for vname, vdispo in all_variants.items():
                vkey = _to_snake(vname)
                try:
                    vdispo_f = float(vdispo)
                except (ValueError, TypeError):
                    vdispo_f = 1.0
                if "primary" in vkey:
                    primary_dispo = vdispo_f
                elif "secondary" in vkey:
                    secondary_dispo = vdispo_f
            results = []
            if primary_dispo is not None:
                results.append(("rifle", primary_dispo))
            if secondary_dispo is not None:
                results.append(("pistol", secondary_dispo))
            return results if results else [("rifle", dispo)]

        elif weapon_type == "bayonet":
            if key.endswith("_melee"):
                return [("melee", dispo)]
            else:
                return [("rifle", dispo)]

        else:
            return [(weapon_type, dispo)]

    def get_base_value(self, api_stat_name: str, weapon_type: str) -> Optional[float]:
        """Return the base value for a stat + weapon type combo."""
        base_key = API_STAT_TO_BASE.get(api_stat_name)
        if base_key is None:
            return None
        stat_values = BASE_VALUES.get(base_key)
        if stat_values is None:
            return None
        return stat_values.get(weapon_type)

    @staticmethod
    def get_bonus_malus(pos_count: int, neg_count: int) -> Tuple[float, float]:
        """Return (pos_mult, neg_mult) for the given stat counts."""
        key = (pos_count, neg_count)
        if key not in BONUS_MALUS:
            raise ValueError(f"No bonus/malus for {pos_count}p{neg_count}n")
        return BONUS_MALUS[key]

    def calculate_grades(self, auction: dict) -> List[dict]:
        """Calculate grades for every attribute on a riven auction.

        Returns a list of dicts, one per attribute, with keys:
        url_name, value, positive, grade_pct, grade_letter, weapon_type,
        base_value, dispo, bonus_malus."""
        item = auction.get("item", {})
        weapon_url_name = item.get("weapon_url_name", "")
        attributes = item.get("attributes", [])
        mod_rank = item.get("mod_rank", 8)

        if not weapon_url_name or not attributes:
            return []

        pos_count = sum(1 for a in attributes if a.get("positive"))
        neg_count = len(attributes) - pos_count
        try:
            pos_mult, neg_mult = self.get_bonus_malus(pos_count, neg_count)
        except ValueError as e:
            return [{
                "url_name": a.get("url_name", ""),
                "value": a.get("value", 0),
                "positive": a.get("positive", True),
                "grade_pct": None, "grade_letter": "?",
                "weapon_type": "?", "base_value": None,
                "dispo": 0, "bonus_malus": 0, "error": str(e),
            } for a in attributes]

        try:
            type_dispo_pairs = self.get_weapon_info(weapon_url_name)
        except KeyError:
            return []

        results = []
        for attr in attributes:
            raw_name = attr.get("url_name", "")
            stat_name = self.resolve_stat(raw_name)
            display_value = attr.get("value", 0)
            raw_value = display_value
            is_positive = attr.get("positive", True)

            # Faction damage uses additive formula: api_val = 1 + bonus
            if stat_name in _FACTION_STATS:
                raw_value = display_value - 1.0

            bonus_malus = pos_mult if is_positive else neg_mult
            if bonus_malus == 0:
                continue

            normalized_value = self._normalize_for_rank(raw_value, mod_rank)

            found = False
            for wtype, wdispo in type_dispo_pairs:
                base_value = self.get_base_value(stat_name, wtype)
                if base_value is None or base_value == 0:
                    continue
                found = True
                expected = base_value * wdispo * abs(bonus_malus)
                if is_positive:
                    grade_val = abs(normalized_value) / expected
                    grade_pct = round((grade_val - 1.0) * 100, 2)
                else:
                    grade_val = abs(normalized_value) / expected
                    grade_pct = round((1.0 - grade_val) * 100, 2)
                grade_letter = grade_to_letter(grade_pct)

                results.append({
                    "url_name": stat_name,
                    "value": display_value,
                    "positive": is_positive,
                    "grade_pct": grade_pct,
                    "grade_letter": grade_letter,
                    "weapon_type": wtype,
                    "base_value": base_value,
                    "dispo": wdispo,
                    "bonus_malus": bonus_malus,
                })

            if not found:
                results.append({
                    "url_name": stat_name,
                    "value": display_value,
                    "positive": is_positive,
                    "grade_pct": None, "grade_letter": "?",
                    "weapon_type": type_dispo_pairs[0][0] if type_dispo_pairs else "?",
                    "base_value": None,
                    "dispo": type_dispo_pairs[0][1] if type_dispo_pairs else 0,
                    "bonus_malus": bonus_malus,
                })

        return results

    def get_riven_variants(self, weapon_url_name: str) -> List[dict]:
        """Return all variants that share a riven family with the given weapon."""
        key = _to_snake(weapon_url_name)
        if key not in self._dispo_index:
            return []
        family, _, _ = self._dispo_index[key]
        family_entry = self._dispo_data.get(family, {})
        all_variants = family_entry.get("variants", {})
        result = []
        for vname, vdispo_str in all_variants.items():
            try:
                vdispo = float(vdispo_str)
            except (ValueError, TypeError):
                vdispo = 1.0
            vkey = _to_snake(vname)
            if vkey in self._dispo_index:
                _, vtype, _ = self._dispo_index[vkey]
            else:
                vtype = family_entry.get("type", "rifle")
            if vtype == "kitgun":
                if "primary" in vkey:
                    vtype = "rifle"
                elif "secondary" in vkey:
                    vtype = "pistol"
            result.append({"name": vname, "type": vtype, "dispo": vdispo})
        return result

    def _calc_variants_internal(
        self, attributes: list, pos_mult: float, neg_mult: float,
        mod_rank: int, variants: list, implausible_threshold: float,
        error_margin: float = 12.0,
    ) -> tuple:
        """Core variant calculation loop.

        Scores each variant by total error% — the sum of how far each
        stat's grade_pct exceeds ±error_margin.  Lower is better.
        """
        results: dict[str, list] = {}
        variant_scores: list[tuple[str, float, int]] = []

        for variant in variants:
            vtype, vdispo, vname = variant["type"], variant["dispo"], variant["name"]
            variant_grades: list = []
            total_error: float = 0.0
            implausible_count = 0

            for attr in attributes:
                raw_name = attr.get("url_name", "")
                stat_name = self.resolve_stat(raw_name)
                display_value = attr.get("value", 0)
                raw_value = display_value
                is_positive = attr.get("positive", True)

                if stat_name in _FACTION_STATS:
                    raw_value = display_value - 1.0

                bonus_malus = pos_mult if is_positive else neg_mult
                if bonus_malus == 0:
                    continue

                normalized_value = self._normalize_for_rank(raw_value, mod_rank)
                base_value = self.get_base_value(stat_name, vtype)
                if base_value is None or base_value == 0:
                    continue

                expected = base_value * vdispo * abs(bonus_malus)
                if is_positive:
                    grade_val = abs(normalized_value) / expected
                    grade_pct = round((grade_val - 1.0) * 100, 2)
                else:
                    grade_val = abs(normalized_value) / expected
                    grade_pct = round((1.0 - grade_val) * 100, 2)
                grade_letter = grade_to_letter(grade_pct)

                # Continuous error: how far outside ±error_margin
                error_pct = max(0.0, abs(grade_pct) - error_margin)
                total_error += error_pct

                # Binary implausible flag (wider threshold, used for rank correction)
                is_implausible = abs(grade_pct) > implausible_threshold
                if is_implausible:
                    implausible_count += 1

                variant_grades.append({
                    "url_name": stat_name,
                    "value": display_value,
                    "positive": is_positive,
                    "grade_pct": grade_pct,
                    "grade_letter": grade_letter,
                    "weapon_type": vtype,
                    "base_value": base_value,
                    "dispo": vdispo,
                    "bonus_malus": bonus_malus,
                    "error_pct": round(error_pct, 2),
                    "implausible": is_implausible,
                })

            variant_scores.append((vname, total_error, implausible_count))
            results[vname] = variant_grades

        return results, variant_scores

    @staticmethod
    def _filter_and_fallback(results: dict, variant_scores: list) -> dict:
        """Select the best variant by lowest total error%.

        variant_scores is [(name, total_error, implausible_count), ...].
        Returns {best_variant_name: [grades]}.
        """
        if not variant_scores:
            return {}
        # Sort by total_error ascending — lowest error wins
        variant_scores.sort(key=lambda x: x[1])
        best_name = variant_scores[0][0]
        return {best_name: results.get(best_name, [])}

    def calculate_grades_all_variants(
        self, auction: dict, implausible_threshold: float = 30.0,
        error_margin: float = 12.0,
    ) -> dict:
        """Calculate grades for every variant in the weapon's riven family.

        Returns the variant with the lowest total error% (sum of how far
        each stat exceeds ±error_margin).  Also auto-detects wrong listed
        rank and retries opposite.

        Returns
        -------
        {
            "best_variant": str,
            "best_error": float,
            "grades": [grade_dicts],        # best variant, flat list
            "all_variants": {name: [grade_dicts]},
            "_rank_correction": {...} | None,
        }
        """
        item = auction.get("item", {})
        weapon_url_name = item.get("weapon_url_name", "")
        attributes = item.get("attributes", [])
        mod_rank = item.get("mod_rank", 8)

        variants = self.get_riven_variants(weapon_url_name)
        if not variants or not attributes:
            return {}

        pos_count = sum(1 for a in attributes if a.get("positive"))
        neg_count = len(attributes) - pos_count
        try:
            pos_mult, neg_mult = self.get_bonus_malus(pos_count, neg_count)
        except ValueError:
            return {}

        results, variant_scores = self._calc_variants_internal(
            attributes, pos_mult, neg_mult, mod_rank, variants,
            implausible_threshold, error_margin,
        )

        # ── Rank correction ──────────────────────────────────────────────
        rank_correction = None
        if mod_rank in (0, 8) and results and variant_scores:
            all_implausible = all(
                all(g.get("implausible", False) for g in grades)
                for grades in results.values()
            )
            if all_implausible:
                test_rank = 8 if mod_rank == 0 else 0
                alt_results, alt_scores = self._calc_variants_internal(
                    attributes, pos_mult, neg_mult, test_rank,
                    variants, implausible_threshold, error_margin,
                )
                orig_best = min(error for _, error, _ in variant_scores)
                alt_best = min(error for _, error, _ in alt_scores)
                if alt_best < orig_best:
                    results, variant_scores = alt_results, alt_scores
                    rank_correction = {
                        "original_rank": mod_rank,
                        "corrected_rank": test_rank,
                    }

        # ── Select best variant ─────────────────────────────────────────
        variant_scores.sort(key=lambda x: x[1])  # by total_error ascending
        best_name, best_error, _ = variant_scores[0]

        return {
            "best_variant": best_name,
            "best_error": round(best_error, 2),
            "grades": results.get(best_name, []),
            "all_variants": results,
            "_rank_correction": rank_correction,
        }

    def format_grades(self, auction: dict) -> str:
        """Human-readable multiline grade string for an auction."""
        grades = self.calculate_grades(auction)
        if not grades:
            return ""
        lines = ["\n  Grades:"]
        for g in grades:
            if g["grade_pct"] is None:
                lines.append(
                    f"    {g['url_name']}: {g['value']} "
                    f"-> ? (no base value for {g['weapon_type']})"
                )
            else:
                direction = "+" if g["grade_pct"] >= 0 else ""
                lines.append(
                    f"    {g['url_name']}: {g['value']} "
                    f"-> {g['grade_letter']} ({direction}{g['grade_pct']}%)"
                )
        return "\n".join(lines)


# ── Backward-compatible module-level API ─────────────────────────────────────
# These keep price_checker.py and bot.py working without changes.

_default_calc: GradeCalculator | None = None


def _get_calc() -> GradeCalculator:
    global _default_calc
    if _default_calc is None:
        _default_calc = GradeCalculator()
    return _default_calc


def load_dispo(path: Path | str | None = None) -> dict:
    """Load dispo.json and return {index, raw}. (kept for backward compat)"""
    calc = GradeCalculator(dispo_path=path) if path else _get_calc()
    return {"index": calc._dispo_index, "raw": calc._dispo_data}


def lookup_weapon(url_name: str, dispo_data: dict) -> Optional[Tuple[str, float]]:
    """Look up (weapon_type, disposition) for a variant. Returns None if not found."""
    key = _to_snake(url_name)
    entry = dispo_data["index"].get(key)
    if entry is None:
        return None
    _, weapon_type, dispo = entry
    return (weapon_type, dispo)


def calculate_all_grades(
    url_name: str,
    pos_entries: list[dict],
    neg_entry: dict | None,
    dispo_data: dict,
) -> dict:
    """Calculate grades for all stats on a riven.

    Args:
        url_name: Weapon API url_name
        pos_entries: List of resolved stat dicts from resolve_stats()
        neg_entry: Resolved negative stat dict (or None)

    Returns:
        {grades: [...], dispo: float|None, weapon_type: str|None, error: str|None}
    """
    result = {
        "grades": [],
        "dispo": None,
        "weapon_type": None,
        "error": None,
    }

    # Build a pseudo-auction dict for GradeCalculator compatibility
    attributes = []
    for e in pos_entries:
        if e.get("api_name"):
            attributes.append({
                "url_name": e["api_name"],
                "value": e.get("value", 0) or 0,
                "positive": True,
            })

    has_neg = neg_entry and neg_entry.get("api_name")
    if has_neg:
        attributes.append({
            "url_name": neg_entry["api_name"],
            "value": neg_entry.get("value", 0) or 0,
            "positive": False,
        })

    auction = {
        "item": {
            "weapon_url_name": url_name,
            "attributes": attributes,
        }
    }

    calc = _get_calc()
    grades = calc.calculate_grades(auction)

    if not grades and not attributes:
        return result

    # Extract dispo and weapon_type from first graded stat
    for g in grades:
        if g.get("dispo"):
            result["dispo"] = g["dispo"]
            result["weapon_type"] = g["weapon_type"]
            break

    # If no grades found, try weapon lookup directly for dispo/type
    if result["weapon_type"] is None:
        try:
            pairs = calc.get_weapon_info(url_name)
            if pairs:
                result["weapon_type"] = pairs[0][0]
                result["dispo"] = pairs[0][1]
        except KeyError:
            result["error"] = f"Weapon '{url_name}' not found in dispo.json"
            return result

    if not grades and attributes:
        result["error"] = "Could not calculate grades (no base values)"
        return result

    # Map grades back to pos_entries + neg_entry order
    positive_grades = [g for g in grades if g.get("positive")]
    negative_grades = [g for g in grades if not g.get("positive")]

    for i, entry in enumerate(pos_entries):
        if i < len(positive_grades):
            g = positive_grades[i]
            grade = {
                "grade_pct": g["grade_pct"],
                "grade_letter": g["grade_letter"],
                "base_value": g["base_value"],
                "bonus_malus": g["bonus_malus"],
                "stat": g["url_name"],
                "value": g["value"],
                "positive": True,
            }
            result["grades"].append(grade)
        else:
            result["grades"].append(None)

    if has_neg:
        if negative_grades:
            g = negative_grades[0]
            grade = {
                "grade_pct": g["grade_pct"],
                "grade_letter": g["grade_letter"],
                "base_value": g["base_value"],
                "bonus_malus": g["bonus_malus"],
                "stat": g["url_name"],
                "value": g["value"],
                "positive": False,
            }
            result["grades"].append(grade)
        else:
            result["grades"].append(None)

    return result

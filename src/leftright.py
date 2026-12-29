"""Left/right Kuva reroll picker for the /leftright command.

decide_leftright(left_ocr, right_ocr, wanted_text) picks the better card
of a Kuva reroll screenshot (left = old roll, right = new roll):

- Padlocks are shared by both cards, so when BOTH the splice and the kuva
  locks are correct the locked stats cancel out and the unlocked weight
  sums (positive_weight minus negative_weight) decide. Splice correct: the
  wanted roll has no splice stat, or it is on the riven with its padlock
  (the splice lock). Lock correct: at least one kuva lock exists on a
  wanted stat (or the accepted curse), every locked stat belongs to the
  wanted roll and both cards have the wanted pattern. A padlock on the
  wanted splice target is the splice lock, not a kuva lock (same as
  build_roll_guide).
- Any doubt on splice or lock -> the roll-guide closeness decides: wanted
  pattern first, then how many wanted positives the card has
  (splice-aware, a held splice component counts before the curse), then
  whether its curse is accepted, then the weight sum.
  The next build_roll_guide steps from the chosen card are included.
- Verdict: "stop" when the chosen card matches the wanted roll itself or
  any combination in the community roll-guide sheet, else "reroll".
"""

import csv
import itertools
import re

from features import _WEAPON_NEG_EXCEPTIONS, _load_abbrev_map
from grading import API_STAT_TO_BASE
from ocr import (
    GUN_ONLY_STATS,
    MELEE_ONLY_STATS,
    process_leftright_image,
    process_riven_image,
)
from roll_guide import (
    _ACRONYMS,
    _SPLICE_RESULTS,
    _canon,
    _is_melee_weapon,
    _recipes_for,
    build_roll_guide,
)
from trash_detector import (
    POS_THRESHOLD,
    ROLLS_CSV_PATH,
    _family_name,
    _load_weights,
    _weight_entry,
)

_base_to_api_cache: dict | None = None
_base_weights_cache: dict | None = None
_harmless_cache: dict = {}
_sheet_rows_cache: dict | None = None

# Base stat name -> roll-guide acronym (both EFF bases share "EFF").
_BASE_ACR = {base: acr for base, acr in _ACRONYMS.items()}

# Acronym -> base stat names (roll_guide._ACRONYMS reversed).
_ACRONYM_BASES: dict = {}
for _base, _acr in _ACRONYMS.items():
    _ACRONYM_BASES.setdefault(_acr, []).append(_base)

# Roll-guide sheet abbreviations/long forms not covered by _ACRONYMS.
_SHEET_TOKENS = {
    "fr": "Fire Rate / Attack Speed",
    "as": "Fire Rate / Attack Speed",
    "wpcc": "Weak Point Critical Chance",
    "wpdmg": "Weak Point Damage",
    "corrosive": "Corrosive Damage",
    "viral": "Viral Damage",
    "electric": "Electricity Damage",
    "impact": "Impact Damage",
    "puncture": "Puncture Damage",
    "slash": "Slash Damage",
    "toxin": "Toxin Damage",
    "zoom": "Zoom",
    "recoil": "Weapon Recoil",
    "finisher damage": "Finisher Damage",
    "initial combo": "Initial Combo",
    "additional combo count chance": "Additional Combo Count Chance",
    "heavy attack wind up speed": "Heavy Attack Windup Speed",
    "magazine capacity": "Magazine Capacity",
    "projectile flight speed": "Projectile Speed",
    "slam attack damage": "Slam Damage",
    "slide attack critical chance": "Critical Chance for Slide Attack",
    "eff": "EFF",  # resolved to melee/ranged efficiency at match time
}
for _base, _acr in _ACRONYMS.items():
    _SHEET_TOKENS.setdefault(_acr.lower(), _base)

_TAG_RE = re.compile(r"\([^)]*\)")


# ── Stat name plumbing ────────────────────────────────────────────────────────

def _base_to_api() -> dict:
    """Base stat name -> api_name accepted by roll_guide._canon.

    Prefers api names that resolve in stat_weights.json.
    """
    global _base_to_api_cache
    if _base_to_api_cache is None:
        weights = _load_weights()
        mapping: dict = {}
        for pass_pct in (False, True):
            for api, base in API_STAT_TO_BASE.items():
                if base in mapping or ("%" in api and not pass_pct):
                    continue
                if pass_pct or _weight_entry(api, weights) is not None:
                    mapping[base] = api
        _base_to_api_cache = mapping
    return _base_to_api_cache


def _weights_by_base() -> dict:
    """Base stat name -> stat_weights.json entry."""
    global _base_weights_cache
    if _base_weights_cache is None:
        out = {}
        for key, entry in _load_weights().items():
            if isinstance(entry, dict):
                out.setdefault(_canon(key), entry)
        _base_weights_cache = out
    return _base_weights_cache


def _weapon_exception_bases(weapon: str) -> set:
    """Base stats that are harmless curses on this weapon family."""
    fam = _family_name(weapon)
    return {
        _canon(stat)
        for wname, stats in _WEAPON_NEG_EXCEPTIONS.items()
        if _family_name(wname) == fam
        for stat in stats
    }


def _harmless_apis(weapon: str) -> list:
    """api names of every harmless curse this weapon can roll (-h)."""
    excluded = GUN_ONLY_STATS if _is_melee_weapon(weapon) else MELEE_ONLY_STATS
    apis = [
        key for key, entry in _load_weights().items()
        if isinstance(entry, dict) and entry.get("harmless")
        and key not in excluded
    ]
    fam = _family_name(weapon)
    for wname, stats in _WEAPON_NEG_EXCEPTIONS.items():
        if _family_name(wname) == fam:
            for stat in stats:
                if stat not in apis:
                    apis.append(stat)
    return apis


def _acr_for(base: str, is_melee: bool) -> str:
    if base == "Fire Rate / Attack Speed":
        return "AS" if is_melee else "FR"
    return _BASE_ACR.get(base, base.upper())


_alias_cache: tuple | None = None


def _alias_maps() -> tuple:
    """stat_aliases.json lookups: (alias -> base stat name,
    multi-word alias -> canonical stat key)."""
    global _alias_cache
    if _alias_cache is None:
        bases: dict = {}
        phrases: dict = {}
        for tok, api in _load_abbrev_map().items():
            base = API_STAT_TO_BASE.get(api, "")
            if not base:
                continue
            if " " in tok:
                phrases[tok] = api
            elif tok not in bases:
                bases[tok] = base
        _alias_cache = (bases, phrases)
    return _alias_cache


def _token_base(tok: str, is_melee: bool) -> str:
    """Wanted-roll acronym/stat token -> base stat name ("" if unknown)."""
    if tok == "EFF":
        return "Heavy Attack Efficiency" if is_melee else "Ammo Efficiency"
    if tok in ("FR", "AS"):
        return "Fire Rate / Attack Speed"
    bases = _ACRONYM_BASES.get(tok)
    if bases:
        return bases[0]
    base = _SHEET_TOKENS.get(tok.lower(), "")
    if base:
        return base
    return _alias_maps()[0].get(tok.lower(), "")


# ── Wanted roll ───────────────────────────────────────────────────────────────

def parse_wanted(text: str, weapon: str) -> dict:
    """Parse a wanted-roll string like 'CC CD VIR -Z' or 'MS VIR DMG -h'.

    Acronyms follow roll_guide._ACRONYMS (plus FR/AS/EFF/WPCC/WPDMG) and
    stat_aliases.json. A '-' token is the wanted curse: '-Z' a specific
    curse, '-h' / '-any' any neg available for the weapon. No curse given
    = any neg available for the weapon. The pattern comes from the number
    of positives (2 or 3).
    """
    is_melee = _is_melee_weapon(weapon)
    text = str(text or "")
    for phrase, canonical in sorted(
        _alias_maps()[1].items(), key=lambda kv: -len(kv[0])
    ):
        text = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", canonical, text,
                      flags=re.I)
    tokens = [t for t in re.split(r"[\s,]+", text.strip()) if t]
    if not tokens:
        raise ValueError("give the wanted roll, e.g. `CC CD VIR -Z`")

    pos_bases: list[str] = []
    neg_bases: list[str] = []
    harmless = False
    unknown: list[str] = []
    for raw in tokens:
        neg = raw[0] in "-−–"
        tok = (raw[1:] if neg else raw).strip().upper()
        if not tok:
            continue
        if neg and tok in ("H", "HARMLESS", "ANY", "*"):
            harmless = True
            continue
        base = _token_base(tok, is_melee)
        if not base:
            unknown.append(raw)
            continue
        target = neg_bases if neg else pos_bases
        if base not in target:
            target.append(base)
    if unknown:
        raise ValueError("unknown stat: " + ", ".join(unknown))
    if len(pos_bases) not in (2, 3):
        raise ValueError("wanted roll needs 2 or 3 positives (e.g. `CC CD VIR -Z`)")
    if not neg_bases:
        harmless = True  # no curse given: any neg available for the weapon

    api = _base_to_api()
    negatives = [api.get(b, b) for b in neg_bases]
    if harmless:
        negatives += [a for a in _available_negs(weapon) if a not in negatives]
    return {
        "pattern": f"{len(pos_bases)}p1n",
        "positives": [api.get(b, b) for b in pos_bases],
        "negatives": negatives,
        "harmless": harmless,
        "infl": is_melee and "Electricity Damage" in pos_bases,
        "_pos_bases": pos_bases,
        "_is_melee": is_melee,
    }


# ── Card helpers ──────────────────────────────────────────────────────────────

def _card_pos_bases(card: dict) -> list[str]:
    return [_canon(p.get("api_name")) for p in card.get("positives") or []]


def _card_neg_base(card: dict) -> str:
    neg = card.get("negative")
    return _canon(neg.get("api_name")) if isinstance(neg, dict) else ""


def _card_has_neg(card: dict) -> bool:
    return isinstance(card.get("negative"), dict)


def _card_pattern(card: dict) -> str:
    return f"{len(card.get('positives') or [])}p{1 if _card_has_neg(card) else 0}n"


def _locked_info(left: dict, right: dict) -> tuple[list, str, dict | None]:
    """Merged padlock info (locks are shared by both cards in-game)."""
    locked: list[str] = []
    for card in (left, right):
        for p in card.get("positives") or []:
            if p.get("locked"):
                base = _canon(p.get("api_name"))
                if base and base not in locked:
                    locked.append(base)
    neg_card = None
    for card in (left, right):
        neg = card.get("negative")
        if isinstance(neg, dict) and neg.get("locked"):
            neg_card = card
            break
    neg_base = _canon(neg_card["negative"].get("api_name")) if neg_card else ""
    return locked, neg_base, neg_card


def _card_weight(card: dict, locked: list, neg_locked: bool,
                 weapon_exc: set) -> tuple[int, list]:
    """Weight sum of the unlocked stats: positives minus the curse."""
    wb = _weights_by_base()
    parts: list[tuple[str, int]] = []
    total = 0
    for p in card.get("positives") or []:
        base = _canon(p.get("api_name"))
        if not base or base in locked:
            continue
        pw = (wb.get(base) or {}).get("positive_weight") or 0
        parts.append((base, pw))
        total += pw
    if _card_has_neg(card) and not neg_locked:
        base = _card_neg_base(card)
        if base:
            if base in weapon_exc:
                nw = 0
            else:
                nw = (wb.get(base) or {}).get("negative_weight") or 0
            parts.append((base, -nw))
            total -= nw
    return total, parts


def _splice_target(wanted: dict) -> str:
    is_melee = wanted["_is_melee"]
    return next(
        (p for p in wanted["_pos_bases"]
         if p in _SPLICE_RESULTS and _recipes_for(is_melee, p)),
        "",
    )


def _matched_wanted(card: dict, wanted: dict) -> list[str]:
    """Wanted positives the card has, counting spliceable pairs."""
    card_set = {b for b in _card_pos_bases(card) if b}
    is_melee = wanted["_is_melee"]
    matched = []
    for w in wanted["_pos_bases"]:
        if w in card_set or any(
            a in card_set and b in card_set for a, b in _recipes_for(is_melee, w)
        ):
            matched.append(w)
    return matched


def _partial_splice(card: dict, wanted: dict) -> list[tuple[str, str]]:
    """(held component, wanted splice stat) for a wanted splice stat the
    card holds one recipe component of but has not completed yet."""
    target = _splice_target(wanted)
    if not target:
        return []
    card_set = {b for b in _card_pos_bases(card) if b}
    if target in card_set:
        return []
    recipes = _recipes_for(wanted["_is_melee"], target)
    if any(a in card_set and b in card_set for a, b in recipes):
        return []
    held: list[str] = []
    for a, b in recipes:
        for comp in (a, b):
            if comp in card_set and comp not in held:
                held.append(comp)
    return [(comp, target) for comp in held]


# ── Stop criterion: wanted roll + roll-guide sheet ───────────────────────────

def _neg_accepted(card: dict, accepted_neg_bases: set) -> bool:
    if not _card_has_neg(card):
        return False
    base = _card_neg_base(card)
    return bool(base) and base in accepted_neg_bases


def _matches_wanted(card: dict, wanted: dict,
                    accepted_neg_bases: set) -> bool:
    if _card_pattern(card) != wanted["pattern"]:
        return False
    cur = _card_pos_bases(card)
    want = wanted["_pos_bases"]
    if len(cur) != len(want) or "" in cur or set(cur) != set(want):
        return False
    if len(want) == 2 and not _splice_target(wanted):
        return True  # 2p1n: the curse is free (same as build_roll_guide)
    return _neg_accepted(card, accepted_neg_bases)


def _sheet_cell_bases(cell: str, is_melee: bool) -> list:
    """'CD > ELEC(infl)' -> [Critical Damage, Electricity Damage]."""
    cleaned = _TAG_RE.sub(" ", cell or "")
    opts: list = []
    for part in re.split(r"[/>]", cleaned):
        tok = re.sub(r"\s+", " ", part.strip().lower().strip("*").strip())
        if not tok:
            continue
        if tok in ("any", "none"):
            if tok.upper() not in opts:
                opts.append(tok.upper())
            continue
        base = _SHEET_TOKENS.get(tok)
        if base == "EFF":
            base = "Heavy Attack Efficiency" if is_melee else "Ammo Efficiency"
        elif base is None and " " in tok:
            # Sheet typo combining two stats: 'IMP Z'
            for sub in tok.split():
                sub_base = _SHEET_TOKENS.get(sub)
                if sub_base and sub_base != "EFF" and sub_base not in opts:
                    opts.append(sub_base)
            continue
        if base and base not in opts:
            opts.append(base)
    return opts


def _parse_sheet_cell(cell: str, is_melee: bool) -> set:
    """'CD > ELEC(infl)' -> {Critical Damage, Electricity Damage}."""
    return set(_sheet_cell_bases(cell, is_melee))


def _load_sheet_rows() -> dict:
    """{weapon family: [(positive cells, negative cell), ...]} from the CSV.

    Continuation rows (empty first column) inherit their weapon's last
    non-blank negative cell.
    """
    global _sheet_rows_cache
    if _sheet_rows_cache is None:
        rows_map: dict = {}
        try:
            with open(ROLLS_CSV_PATH, "r", encoding="utf-8") as f:
                weapon = None
                last_neg = ""
                for row in csv.reader(f):
                    if not row or all(not c.strip() for c in row):
                        continue
                    first = row[0].strip()
                    if first.startswith("["):
                        weapon = _family_name(first.strip("[]"))
                        last_neg = ""
                        rows_map.setdefault(weapon, [])
                    if not weapon:
                        continue
                    neg_cell = row[6] if len(row) > 6 else ""
                    if neg_cell.strip():
                        last_neg = neg_cell
                    if not any(c.strip() for c in row[1:4]):
                        continue
                    rows_map[weapon].append((tuple(row[1:4]), last_neg))
        except (OSError, ValueError):
            rows_map = {}
        _sheet_rows_cache = rows_map
    return _sheet_rows_cache


def _available_negs(weapon: str) -> list:
    """api names of the negatives available for this weapon: every stat in
    the roll-guide sheet's negative column for the weapon family, else the
    harmless list."""
    is_melee = _is_melee_weapon(weapon)
    bases: list[str] = []
    for _pos_cells, neg_cell in _load_sheet_rows().get(_family_name(weapon), []):
        for base in _sheet_cell_bases(neg_cell, is_melee):
            if base not in ("ANY", "NONE") and base not in bases:
                bases.append(base)
    if not bases:
        return _harmless_apis(weapon)
    api = _base_to_api()
    return [api.get(b, b) for b in bases]


def _row_pos_match(pos: list[str], cols: list[set]) -> bool:
    """Can the card's positives fill the row's columns (ANY wildcard,
    NONE = empty slot for 2-positive cards)?"""
    k = len(pos)
    if len(cols) != 3:
        return False
    for perm in itertools.permutations(range(3), k):
        if any(not ("ANY" in cols[j] or pos[i] in cols[j])
               for i, j in enumerate(perm)):
            continue
        if all("NONE" in cols[j] for j in range(3) if j not in perm):
            return True
    return False


def _matches_sheet(card: dict, weapon: str, is_melee: bool) -> bool:
    """True when the card is any combination on the weapon's sheet rows."""
    raw_rows = _load_sheet_rows().get(_family_name(weapon), [])
    pos = _card_pos_bases(card)
    if not raw_rows or len(pos) not in (2, 3) or "" in pos:
        return False
    has_neg = _card_has_neg(card)
    neg_base = _card_neg_base(card)
    if has_neg and not neg_base:
        return False
    for pos_cells, neg_cell in raw_rows:
        cols = [_parse_sheet_cell(c, is_melee) for c in pos_cells]
        if not _row_pos_match(pos, cols):
            continue
        neg_opts = _parse_sheet_cell(neg_cell, is_melee)
        if has_neg:
            if "ANY" in neg_opts or neg_base in neg_opts:
                return True
        elif "ANY" in neg_opts or "NONE" in neg_opts:
            return True
    return False


# ── Decision ──────────────────────────────────────────────────────────────────

def decide_leftright(left_ocr: dict, right_ocr: dict, wanted_text: str,
                     show_weights: bool = False) -> dict:
    """Pick the better card and verdict. Returns {"error": ...} or result
    dict with a ready-to-send "text"."""
    weapon = (
        (left_ocr or {}).get("weapon") or (right_ocr or {}).get("weapon") or ""
    ).strip()
    if not weapon:
        return {"error": "couldn't read the weapon name from the screenshot"}
    try:
        wanted = parse_wanted(wanted_text, weapon)
    except ValueError as e:
        return {"error": str(e)}

    is_melee = wanted["_is_melee"]
    cards = {"Left": left_ocr, "Right": right_ocr}
    locked, neg_locked_base, neg_locked_card = _locked_info(left_ocr, right_ocr)
    neg_locked = neg_locked_card is not None
    accepted_neg_bases = {_canon(n) for n in wanted["negatives"]}
    want_pos = set(wanted["_pos_bases"])
    weapon_exc = _weapon_exception_bases(weapon)

    def neg_accepted(base: str) -> bool:
        return bool(base) and base in accepted_neg_bases

    splice_target = _splice_target(wanted)
    # Splice correct: no wanted splice stat, or it is on the riven with its
    # splice lock (padlock). Any doubt on splice or lock -> roll guide.
    splice_ok = not splice_target or splice_target in locked
    kuva_locked = [b for b in locked if b != splice_target]
    lock_ok = (
        (bool(kuva_locked) or neg_locked)
        and all(b in want_pos for b in kuva_locked)
        and (not neg_locked or neg_accepted(neg_locked_base))
        and all(_card_pattern(c) == wanted["pattern"] for c in cards.values())
    )
    locks_correct = splice_ok and lock_ok

    scores = {
        side: _card_weight(card, locked, neg_locked, weapon_exc)
        for side, card in cards.items()
    }

    matches = {
        side: (
            _matches_wanted(card, wanted, accepted_neg_bases),
            _matches_sheet(card, weapon, is_melee),
        )
        for side, card in cards.items()
    }

    rank_info: dict = {}
    if locks_correct:
        method = "weights"
    else:
        method = "guide"
        free_neg = wanted["pattern"] == "2p1n" and not _splice_target(wanted)
        for side, card in cards.items():
            pattern_ok = _card_pattern(card) == wanted["pattern"]
            matched = _matched_wanted(card, wanted)
            partial = _partial_splice(card, wanted)
            if free_neg:
                neg_ok = _card_has_neg(card)
            else:
                neg_ok = _neg_accepted(card, accepted_neg_bases)
            rank_info[side] = {
                "pattern": _card_pattern(card),
                "pattern_ok": pattern_ok,
                "matched": matched,
                "partial": partial,
                "neg_ok": neg_ok,
                "rank": (1 if pattern_ok else 0, len(matched), len(partial),
                         1 if neg_ok else 0, scores[side][0]),
            }

    stop_sides = [s for s in ("Left", "Right") if matches[s][0] or matches[s][1]]
    override = len(stop_sides) == 1
    if override:
        # A card that is already the wanted roll / a sheet combo beats
        # whatever the weight or guide comparison says about the other card.
        pick = stop_sides[0]
    elif method == "weights":
        pick = "Left" if scores["Left"][0] >= scores["Right"][0] else "Right"
    else:
        pick = ("Left" if rank_info["Left"]["rank"] >= rank_info["Right"]["rank"]
                else "Right")

    chosen = cards[pick]
    wanted_match, sheet_match = matches[pick]
    verdict = "stop" if (wanted_match or sheet_match) else "reroll"
    best_score = max(scores["Left"][0], scores["Right"][0])
    both_bad = method == "weights" and verdict == "reroll" and best_score <= POS_THRESHOLD

    missing_pos: list[str] = []
    neg_options: list[str] = []
    if both_bad:
        # Only the locked stats survive a reroll; the unlocked positives and
        # the curse have to land again.
        missing_pos = [b for b in wanted["_pos_bases"] if b not in locked]
        neg_is_free = wanted["pattern"] == "2p1n" and not splice_target
        if not neg_locked and not neg_is_free:
            for n in wanted["negatives"]:
                base = _canon(n)
                if base and base not in neg_options:
                    neg_options.append(base)

    guide_lines: list[str] = []
    if method == "guide" and verdict == "reroll":
        guide_wanted = {
            "pattern": wanted["pattern"],
            "positives": wanted["positives"],
            "negatives": wanted["negatives"],
            "infl": wanted["infl"],
        }
        guide_lines = build_roll_guide(chosen, guide_wanted)

    unresolved = []
    for card in (left_ocr, right_ocr):
        items = list(card.get("positives") or [])
        if isinstance(card.get("negative"), dict):
            items.append(card["negative"])
        for p in items:
            if not _canon(p.get("api_name")):
                name = p.get("ocr_name") or p.get("api_name") or "?"
                if name not in unresolved:
                    unresolved.append(name)

    result = {
        "weapon": weapon,
        "wanted_text": str(wanted_text or "").strip(),
        "pattern": wanted["pattern"],
        "wanted_bases": wanted["_pos_bases"],
        "is_melee": is_melee,
        "method": method,
        "pick": pick,
        "verdict": verdict,
        "wanted_match": wanted_match,
        "sheet_match": sheet_match,
        "override": override,
        "both_bad": both_bad,
        "missing_pos": missing_pos,
        "neg_options": neg_options,
        "locked_pos": locked,
        "kuva_locked": kuva_locked,
        "splice_target": splice_target,
        "splice_ok": splice_ok,
        "lock_ok": lock_ok,
        "neg_locked_base": neg_locked_base,
        "scores": scores,
        "rank_info": rank_info,
        "guide_lines": guide_lines,
        "unresolved": unresolved,
    }
    result["text"] = _format(result, show_weights=show_weights)
    return result


def _format(res: dict, show_weights: bool = False) -> str:
    is_melee = res["is_melee"]
    lines = [
        "**Feature still in early development, it can be wrong ask riven guides to be sure**",
        "",
        f"**{res['weapon']}** - wanted: {res['wanted_text']}",
    ]

    locks_disp = [_acr_for(b, is_melee) for b in res["locked_pos"]]
    if res["neg_locked_base"]:
        locks_disp.append("−" + _acr_for(res["neg_locked_base"], is_melee))

    body: list[str] = []
    if res["override"]:
        pass  # a matching card was picked outright — comparison would mislead
    elif res["method"] == "weights":
        body.append(
            f"Locks OK: {', '.join(locks_disp)} - comparing unlocked stats"
        )
        if show_weights:
            for side in ("Left", "Right"):
                total, parts = res["scores"][side]
                parts_txt = ", ".join(
                    f"{_acr_for(b, is_melee)} +{w}" if w >= 0
                    else f"−{_acr_for(b, is_melee)} {abs(w)}"
                    for b, w in parts
                ) or "no unlocked stats"
                total_txt = str(total) if total >= 0 else f"−{abs(total)}"
                body.append(f"{side}: {parts_txt} = **{total_txt}**")
    else:
        parts = []
        if not res["splice_ok"]:
            parts.append(
                f"splice not done ({_acr_for(res['splice_target'], is_melee)})"
            )
        if not res["lock_ok"]:
            bad = [_acr_for(b, is_melee) for b in res["kuva_locked"]]
            if res["neg_locked_base"]:
                bad.append("−" + _acr_for(res["neg_locked_base"], is_melee))
            if bad:
                parts.append(f"locks not correct ({', '.join(bad)} locked)")
            elif locks_disp:
                parts.append(
                    f"no kuva lock ({', '.join(locks_disp)} is the splice lock)"
                )
            else:
                parts.append("no locks")
        if parts:
            parts[0] = parts[0][:1].upper() + parts[0][1:]
            body.append(", ".join(parts) + " - roll-guide closeness")
        else:
            body.append("Roll-guide closeness")
        for side in ("Left", "Right"):
            info = res["rank_info"][side]
            if not info["pattern_ok"]:
                body.append(
                    f"{side}: pattern {info['pattern']} (needs {res['pattern']})"
                )
                continue
            matched = info["matched"]
            m_txt = f"{len(matched)}/{len(res['wanted_bases'])} wanted"
            if matched:
                m_txt += " (" + ", ".join(
                    _acr_for(b, is_melee) for b in matched
                ) + ")"
            if info["partial"]:
                m_txt += ", " + ", ".join(
                    f"{_acr_for(c, is_melee)} toward {_acr_for(w, is_melee)}"
                    for c, w in info["partial"]
                )
            body.append(
                f"{side}: {info['pattern']}, {m_txt}, "
                f"{'neg ok' if info['neg_ok'] else 'neg not ok'}"
            )
    if body:
        lines.append("")
        lines.extend(body)

    verdict_line = f"**{res['pick']} - {res['verdict']}**"
    reasons = []
    if res["wanted_match"]:
        reasons.append("matches wanted roll")
    if res["sheet_match"]:
        reasons.append("matches roll-guide sheet")
    if reasons:
        verdict_line += f" ({' + '.join(reasons)})"
    if res["both_bad"]:
        verdict_line += (
            " - both rolls are bad, doesn't really matter, pick either and reroll"
        )
        target_bits = []
        if res["missing_pos"]:
            acrs = [_acr_for(b, is_melee) for b in res["missing_pos"]]
            if len(acrs) == 1:
                target_bits.append(f"your last positive is {acrs[0]}")
            else:
                target_bits.append(f"your last positives are {' + '.join(acrs)}")
        if res["neg_options"]:
            negs = [_acr_for(b, is_melee) for b in res["neg_options"]]
            target_bits.append(f"your negative is {' or '.join(negs)}")
        if target_bits:
            verdict_line += " until " + " and ".join(target_bits)
    lines.append("")
    lines.append(verdict_line)

    if res["guide_lines"]:
        lines.append("")
        lines.append(f"Roll guide from {res['pick']}:")
        lines.extend(res["guide_lines"])
    if res["unresolved"]:
        lines.append("")
        lines.append("⚠ unrecognized OCR stat: " + ", ".join(res["unresolved"]))
    return "\n".join(lines)


def analyze_leftright_image(image_bytes: bytes, wanted_text: str,
                            show_weights: bool = False) -> dict:
    """OCR a reroll screenshot and decide. {"error": ...} or result + "text"."""
    ocr = process_leftright_image(image_bytes)
    if ocr.get("error"):
        return {"error": ocr["error"]}
    return decide_leftright(ocr["left"], ocr["right"], wanted_text,
                            show_weights=show_weights)


def analyze_rollguide_image(image_bytes: bytes, wanted_text: str) -> dict:
    """OCR one riven screenshot and build the roll guide from it.
    {"error": ...} or {"text": ...}."""
    ocr = process_riven_image(image_bytes)
    if ocr.get("error"):
        err = "no text detected" if ocr["error"] == "no_text" else str(ocr["error"])
        return {"error": err}
    weapon = (ocr.get("weapon") or "").strip()
    if not weapon:
        return {"error": "couldn't read the weapon name from the screenshot"}
    try:
        wanted = parse_wanted(wanted_text, weapon)
    except ValueError as e:
        return {"error": str(e)}
    is_melee = wanted["_is_melee"]

    unresolved: list[str] = []

    def stat_txt(p: dict, neg: bool = False) -> str:
        base = _canon(p.get("api_name"))
        if base:
            acr = _acr_for(base, is_melee)
        else:
            acr = str(p.get("ocr_name") or p.get("api_name") or "?")
            if acr not in unresolved:
                unresolved.append(acr)
        if neg:
            acr = "−" + acr
        return f"{acr} (locked)" if p.get("locked") else acr

    card_parts = [stat_txt(p) for p in ocr.get("positives") or []]
    if isinstance(ocr.get("negative"), dict):
        card_parts.append(stat_txt(ocr["negative"], neg=True))

    guide_lines = build_roll_guide(ocr, {
        "pattern": wanted["pattern"],
        "positives": wanted["positives"],
        "negatives": wanted["negatives"],
        "infl": wanted["infl"],
    })
    lines = [
        "**Feature still in early development, it can be wrong ask riven guides to be sure**",
        "",
        f"**{weapon}** - wanted: {str(wanted_text or '').strip()}",
        f"Card: {_card_pattern(ocr)}, {', '.join(card_parts)}",
        "",
        *guide_lines,
    ]
    if unresolved:
        lines.append("")
        lines.append("⚠ unrecognized OCR stat: " + ", ".join(unresolved))
    return {"text": "\n".join(lines)}

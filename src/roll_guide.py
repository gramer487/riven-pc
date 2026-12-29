"""Step-by-step riven rolling guide.

build_roll_guide(ocr_result, wanted) turns a riven (OCR/auction-shaped dict)
plus a wanted roll into numbered instructions using Warframe's riven stat
locking and splicing rules. Acronyms match the community roll guide sheet.
"""

import json
import re
from pathlib import Path
from urllib.parse import unquote

from grading import API_STAT_TO_BASE

WEAPONS_PATH = Path(__file__).parent.parent / "data" / "weapons.json"

# Spellings not covered by API_STAT_TO_BASE (OCR emits "damage" for guns;
# see ocr._disambiguate_stat).
_EXTRA_ALIASES = {"damage": "base_damage_/_melee_damage"}

# Sheet acronyms, keyed by grading base stat name.
_ACRONYMS = {
    "Multishot": "MS",
    "Damage / Melee Damage": "DMG",
    "Critical Chance": "CC",
    "Critical Damage": "CD",
    "Weak Point Critical Chance": "WPC",
    "Weak Point Damage": "WPD",
    "Status Damage": "SDMG",
    "Status Chance": "SC",
    "Status Duration": "SD",
    "Range": "RNG",
    "Punch Through": "PT",
    "Reload Speed": "RLS",
    "Heavy Attack Efficiency": "EFF",
    "Ammo Efficiency": "EFF",
    "Heavy Attack Damage": "HDMG",
    "Heavy Attack Windup Speed": "WUP",
    "Slam Damage": "SLAM",
    "Parry Angle": "PARRY",
    "Initial Combo": "IC",
    "Additional Combo Count Chance": "CCC",
    "Finisher Damage": "FIN",
    "Critical Chance for Slide Attack": "SLIDE",
    "Toxin Damage": "TOX",
    "Electricity Damage": "ELEC",
    "Corrosive Damage": "COR",
    "Viral Damage": "VIR",
    "Gas Damage": "GAS",
    "Radiation Damage": "RAD",
    "Blast Damage": "BLAST",
    "Magnetic Damage": "MAG",
    "Heat Damage": "HEAT",
    "Cold Damage": "COLD",
    "Impact Damage": "IMP",
    "Puncture Damage": "PUNC",
    "Slash Damage": "SL",
    "Magazine Capacity": "MC",
    "Ammo Maximum": "AMMO",
    "Projectile Speed": "PFS",
    "Weapon Recoil": "REC",
    "Zoom": "Z",
    "Damage vs. Grineer": "DTG",
    "Damage vs. Corpus": "DTC",
    "Damage vs. Infested": "DTI",
    "Damage vs. Orokin": "DTO",
    "Damage vs. Techrot": "DTT",
    "Damage vs. Scaldra": "DTS",
}

# Known splice recipes: result -> [(component, component), ...].
_ALL_RECIPES = {
    "Status Damage": [("Damage / Melee Damage", "Status Chance")],
    "Gas Damage": [("Toxin Damage", "Heat Damage")],
    "Corrosive Damage": [("Toxin Damage", "Electricity Damage")],
    "Viral Damage": [("Toxin Damage", "Cold Damage")],
    "Radiation Damage": [("Heat Damage", "Electricity Damage")],
    "Blast Damage": [("Heat Damage", "Cold Damage")],
    "Magnetic Damage": [("Electricity Damage", "Cold Damage")],
    "Damage vs. Orokin": [("Damage vs. Corpus", "Damage vs. Grineer")],
    "Damage vs. Techrot": [("Damage vs. Corpus", "Damage vs. Infested")],
    "Damage vs. Scaldra": [("Damage vs. Infested", "Damage vs. Grineer")],
}
_RANGED_RECIPES = {
    "Weak Point Damage": [
        ("Damage / Melee Damage", "Zoom"),
        ("Damage / Melee Damage", "Multishot"),
    ],
    "Weak Point Critical Chance": [
        ("Critical Chance", "Zoom"),
        ("Critical Chance", "Multishot"),
    ],
    "Ammo Efficiency": [
        ("Magazine Capacity", "Reload Speed"),
        ("Weapon Recoil", "Ammo Maximum"),
    ],
    "Magazine Reload While Holstered": [
        ("Ammo Maximum", "Reload Speed"),
        ("Ammo Maximum", "Magazine Capacity"),
    ],
}
_MELEE_RECIPES = {
    "Heavy Attack Damage": [
        ("Heavy Attack Efficiency", "Additional Combo Count Chance"),
    ],
    "Heavy Attack Windup Speed": [
        ("Heavy Attack Efficiency", "Combo Duration"),
    ],
    "Parry Angle": [("Fire Rate / Attack Speed", "Range")],
    "Slam Damage": [("Damage / Melee Damage", "Fire Rate / Attack Speed")],
}
_SPLICE_RESULTS = set(_ALL_RECIPES) | set(_RANGED_RECIPES) | set(_MELEE_RECIPES)

# Lock target sentinel for the negative stat line.
_NEG_LOCK = "__negative__"

_weapon_types: dict | None = None


def _canon(name) -> str:
    """Any stat spelling -> grading base stat name ("" when missing)."""
    low = unquote(str(name or "")).strip().lower()
    if not low:
        return ""
    low = _EXTRA_ALIASES.get(low, low)
    return API_STAT_TO_BASE.get(low, low)


def _is_melee_weapon(weapon: str) -> bool:
    global _weapon_types
    if _weapon_types is None:
        try:
            with open(WEAPONS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            types = {}
            for key, info in data.items():
                if not isinstance(info, dict):
                    continue
                types[key.lower()] = info.get("type", "")
                if info.get("display"):
                    types.setdefault(info["display"].lower(), info.get("type", ""))
            _weapon_types = types
        except (OSError, ValueError, AttributeError):
            _weapon_types = {}
    return _weapon_types.get(str(weapon or "").lower()) == "melee"


def _recipes_for(is_melee: bool, target: str) -> list[tuple[str, str]]:
    own = _MELEE_RECIPES if is_melee else _RANGED_RECIPES
    other = _RANGED_RECIPES if is_melee else _MELEE_RECIPES
    recipes = _ALL_RECIPES.get(target, []) + own.get(target, [])
    if not recipes:
        recipes = other.get(target, [])
    return recipes


def build_roll_guide(ocr_result: dict, wanted: dict) -> list[str]:
    """Numbered rolling steps from the current riven to the wanted roll.

    ocr_result: OCR/auction-shaped riven dict (weapon, positives
        [{api_name, value, locked?}], negative {api_name, value, locked?}
        or None). A stat with locked=True is currently padlocked in-game.
    wanted: {
        "pattern": "3p1n" | "2p1n",
        "positives": ["critical_chance", "critical_damage", ...],  # ordered
        "negatives": ["impact_damage", ...],  # every acceptable curse
        "infl": False,  # sheet row tagged (infl): lock ELEC first
    }

    Returns [header, "", "1. ...", "2. ..."].
    """
    weapon = ocr_result.get("weapon") or "Unknown"
    is_melee = _is_melee_weapon(weapon)

    cur_pos = [_canon(p.get("api_name")) for p in ocr_result.get("positives") or []]
    neg_obj = ocr_result.get("negative")
    has_cur_neg = isinstance(neg_obj, dict)
    cur_neg = _canon(neg_obj.get("api_name")) if has_cur_neg else ""

    want_pos: list[str] = []
    for raw in wanted.get("positives") or []:
        stat = _canon(raw)
        if stat and stat not in want_pos:
            want_pos.append(stat)

    want_negs: list[str] = []
    any_neg = False
    for raw in wanted.get("negatives") or []:
        stat = _canon(raw)
        if stat in ("any", "*"):
            any_neg = True
        elif stat and stat not in want_negs:
            want_negs.append(stat)
    accept_any_neg = any_neg or not want_negs

    m = re.fullmatch(r"(\d+)p(\d+)n", str(wanted.get("pattern") or "").strip().lower())
    if m:
        n_pos_want, n_neg_want = int(m.group(1)), int(m.group(2))
    else:
        n_pos_want, n_neg_want = len(want_pos), 1
    pattern = f"{n_pos_want}p{n_neg_want}n"
    cur_pattern = f"{len(cur_pos)}p{1 if has_cur_neg else 0}n"
    cur_set = {p for p in cur_pos if p}

    def acr(stat: str) -> str:
        if stat == "Fire Rate / Attack Speed":
            return "AS" if is_melee else "FR"
        return _ACRONYMS.get(stat, stat.upper())

    def is_neg_ok(stat: str) -> bool:
        return accept_any_neg or stat in want_negs

    want_acrs = [acr(p) for p in want_pos]
    harm = (
        "any neg" if accept_any_neg
        else "a harmless neg (" + " / ".join(acr(n) for n in want_negs) + ")"
    )

    splice_target = next(
        (p for p in want_pos
         if p in _SPLICE_RESULTS and _recipes_for(is_melee, p)),
        "",
    )

    # Currently locked stat: a stat name, _NEG_LOCK for the negative line,
    # or "" when nothing is locked. A padlock on the wanted spliced stat is
    # the splice lock (it stays locked as long as the stat is on the riven),
    # not a kuva lock to swap around.
    spliced_locked = ""
    cur_lock = ""
    locked_pos: list[str] = []
    for p in ocr_result.get("positives") or []:
        if p.get("locked"):
            stat = _canon(p.get("api_name"))
            if not stat or stat in locked_pos:
                continue
            locked_pos.append(stat)
            if stat == splice_target:
                spliced_locked = stat
                continue
            if not cur_lock:
                cur_lock = stat
    if not cur_lock and has_cur_neg and neg_obj.get("locked"):
        cur_lock = _NEG_LOCK

    # ── Header + already-done check ──
    if n_neg_want == 0:
        tail = ""
    elif n_pos_want == 2 and not splice_target:
        if accept_any_neg or len(want_negs) > 2:
            tail = " + any neg"
        else:
            tail = " + harmless neg"
    else:
        tail = " + harmless neg"
    header = f"{weapon} → {' + '.join(want_acrs)}{tail}"

    if (cur_pattern == pattern and cur_set == set(want_pos)
            and len(cur_pos) == len(want_pos)):
        neg_ok = (
            n_neg_want == 0
            or (n_pos_want == 2 and not splice_target)
            or (has_cur_neg and is_neg_ok(cur_neg))
        )
        if neg_ok:
            return [header, "", "Already done - this riven matches the wanted roll."]

    # ── Steps helpers ──
    def lock_label(target: str) -> str:
        if target == _NEG_LOCK:
            return f"the negative (−{acr(cur_neg)})" if cur_neg else "the negative"
        return acr(target)

    def lock_verb(target: str) -> str:
        """'Lock X' / 'Keep X locked' / 'Swap the lock from Y to X'."""
        nonlocal cur_lock
        if not cur_lock:
            return f"Lock {lock_label(target)}"
        current = cur_lock
        cur_lock = ""  # later steps run after this instruction settles the lock
        if current == target:
            return f"Keep {lock_label(target)} locked"
        return f"Swap the lock from {lock_label(current)} to {lock_label(target)}"

    def pick_held(matched: list[str]) -> str:
        # Prefer the locked stat as the held one when it is a wanted positive.
        return cur_lock if cur_lock in matched else matched[0]

    steps: list[str] = []
    if cur_pattern != pattern:
        locked_now = [lock_label(s) for s in locked_pos]
        if cur_lock == _NEG_LOCK:
            locked_now.append(lock_label(cur_lock))
        if locked_now:
            # A lock (spliced or kuva) freezes the pattern, so it has to come
            # off before rerolling.
            steps.append(
                f"Unlock {' and '.join(locked_now)} first (locks freeze the "
                f"pattern), then roll with nothing locked until {pattern}."
            )
        else:
            steps.append(f"Roll with nothing locked until {pattern}.")
        cur_pos = []
        cur_set = set()
        cur_neg = ""
        has_cur_neg = n_neg_want > 0
        cur_lock = ""
        spliced_locked = ""

    def neg_lock(roll_target: str) -> str:
        if cur_neg or has_cur_neg:
            return (f"{lock_verb(_NEG_LOCK)} to hold {pattern}, "
                    f"roll until {roll_target}.")
        return f"Roll until {roll_target}."

    def opts(names: list[str]) -> str:
        if len(names) == 1:
            return names[0]
        if len(names) == 2:
            return f"{names[0]} or {names[1]}"
        return " / ".join(names)

    def other_phrase(names: list[str]) -> str:
        if len(names) == 2:
            return f"the other of {names[0]} / {names[1]}"
        return f"the other {len(names) - 1} of {' / '.join(names)}"

    # ── Spliced target ──
    if splice_target:
        s_acr = acr(splice_target)
        others = [p for p in want_pos if p != splice_target]
        other_acrs = [acr(p) for p in others]
        recipes = _recipes_for(is_melee, splice_target)
        comps: list[str] = []
        for a, b in recipes:
            for c in (a, b):
                if c not in comps:
                    comps.append(c)

        def partners(comp: str) -> list[str]:
            out = []
            for a, b in recipes:
                mate = b if a == comp else a if b == comp else None
                if mate and mate not in out:
                    out.append(mate)
            return out

        def splice_roll_prefix() -> str:
            if cur_lock and cur_lock != splice_target:
                return (f"Unlock {lock_label(cur_lock)}, then roll with only "
                        f"{s_acr} locked")
            return f"Roll with only {s_acr} locked"

        def post_splice(matched_other: list[str], neg_known: bool) -> None:
            if n_pos_want == 3:
                if accept_any_neg or len(want_negs) > 2:
                    if matched_other:
                        held = pick_held(matched_other)
                        need = [acr(o) for o in others if o != held]
                        steps.append(
                            f"{lock_verb(held)}, roll until {' + '.join(need)} "
                            f"+ {harm}. Done."
                        )
                    else:
                        steps.append(
                            f"{splice_roll_prefix()} until "
                            f"{opts(other_acrs)} → lock it."
                        )
                        steps.append(
                            f"Roll until {other_phrase(other_acrs)} + {harm}. Done."
                        )
                elif neg_known and is_neg_ok(cur_neg):
                    steps.append(
                        f"{lock_verb(_NEG_LOCK)}, roll until "
                        f"{' + '.join(other_acrs)}. Done."
                    )
                else:
                    steps.append(
                        f"{splice_roll_prefix()} until {harm} → lock it."
                    )
                    steps.append(f"Roll until {' + '.join(other_acrs)}. Done.")
            else:  # 2p1n
                o_acr = other_acrs[0]
                if matched_other:
                    held = pick_held(matched_other)
                    steps.append(f"{lock_verb(held)}, roll until {harm}. Done.")
                elif neg_known and is_neg_ok(cur_neg):
                    steps.append(
                        f"{lock_verb(_NEG_LOCK)}, roll until "
                        f"{o_acr}. Done."
                    )
                else:
                    steps.append(
                        f"{splice_roll_prefix()} until {o_acr} or {harm} "
                        f"→ lock whichever shows first."
                    )
                    steps.append("Roll until the remaining one lands. Done.")

        neg_known = bool(cur_neg)
        if splice_target in cur_set:
            post_splice([p for p in others if p in cur_set], neg_known)
        else:
            pair = next(
                ((a, b) for a, b in recipes if a in cur_set and b in cur_set),
                None,
            )
            if pair:
                a, b = pair
                steps.append(f"Splice {acr(a)} + {acr(b)} → {s_acr} (locked).")
                if cur_lock in pair:
                    cur_lock = ""  # the spliced stat replaces the locked one
                leftover = [p for p in others if p in cur_set and p not in pair]
                post_splice(leftover, neg_known)
            else:
                comp = next((c for c in comps if c in cur_set), None)
                if comp:
                    partner_acrs = [acr(p) for p in partners(comp)]
                    steps.append(
                        f"{lock_verb(comp)} to hold {pattern}, roll until "
                        f"{opts(partner_acrs)} → splice into {s_acr} (locked)."
                    )
                    post_splice([], False)
                else:
                    steps.append(neg_lock(opts([acr(c) for c in comps])))
                    if len(recipes) == 1:
                        a, b = recipes[0]
                        steps.append(
                            f"Lock it, roll until the other of {acr(a)} / {acr(b)} "
                            f"→ splice into {s_acr} (locked)."
                        )
                    else:
                        pairs = " or ".join(
                            f"{acr(a)} + {acr(b)}" for a, b in recipes
                        )
                        steps.append(
                            f"Lock it, roll until its partner ({pairs}) "
                            f"→ splice into {s_acr} (locked)."
                        )
                    post_splice([], False)

    # ── Spliceless target ──
    else:
        matched = [p for p in want_pos if p in cur_set]
        many = accept_any_neg or len(want_negs) > 2
        neg_good_known = bool(cur_neg) and is_neg_ok(cur_neg)
        elec = "Electricity Damage"
        elec_acr = acr(elec)
        infl = bool(wanted.get("infl")) and elec in want_pos

        if infl:
            rest_acrs = [acr(p) for p in want_pos if p != elec]
            if elec in cur_set:
                steps.append(
                    f"{lock_verb(elec)}, roll until {' + '.join(rest_acrs)} "
                    f"+ {harm}. Done."
                )
            elif matched:
                held = pick_held(matched)
                if cur_lock and cur_lock != held:
                    keep = (f"Swap the lock from {lock_label(cur_lock)} "
                            f"to {acr(held)}")
                else:
                    keep = f"Keep {acr(held)} locked"
                steps.append(
                    f"{keep} (holds {pattern}), roll until "
                    f"{elec_acr} → lock {elec_acr}."
                )
                steps.append(
                    f"Roll until {' + '.join(rest_acrs)} + {harm}. Done."
                )
            else:
                steps.append(neg_lock(f"{elec_acr} → lock {elec_acr}"))
                steps.append(
                    f"Roll until {' + '.join(rest_acrs)} + {harm}. Done."
                )
        elif n_pos_want == 3:
            if many:
                if matched:
                    held = pick_held(matched)
                    need = [acr(p) for p in want_pos if p != held]
                    steps.append(
                        f"{lock_verb(held)}, roll until {' + '.join(need)} "
                        f"+ {harm}. Done."
                    )
                else:
                    steps.append(neg_lock(opts(want_acrs)))
                    steps.append(
                        f"Lock it, roll until {other_phrase(want_acrs)} "
                        f"+ {harm}. Done."
                    )
            else:  # 1-2 good negatives: hold the negative, fish for positives
                if neg_good_known:
                    steps.append(
                        f"{lock_verb(_NEG_LOCK)} to hold {pattern}, "
                        f"roll until {' + '.join(want_acrs)}. Done."
                    )
                elif matched:
                    held = pick_held(matched)
                    steps.append(
                        f"{lock_verb(held)}, roll until {other_phrase(want_acrs)} "
                        f"+ {harm}. Done."
                    )
                else:
                    steps.append(neg_lock(opts(want_acrs)))
                    steps.append(
                        f"Lock it, roll until {other_phrase(want_acrs)} "
                        f"+ {harm}. Done."
                    )
        else:  # 2p1n
            if many:
                if matched:
                    held = pick_held(matched)
                    other = next(p for p in want_pos if p != held)
                    steps.append(f"{lock_verb(held)}, roll until {acr(other)}. Done.")
                else:
                    steps.append(neg_lock(opts(want_acrs)))
                    steps.append(
                        f"Lock it, roll until {other_phrase(want_acrs)}. Done."
                    )
            else:  # ≤2 good negatives: offer both routes
                if matched and neg_good_known:
                    held = pick_held(matched)
                    other = next(p for p in want_pos if p != held)
                    if cur_lock == _NEG_LOCK:
                        steps.append(
                            f"Keep the negative (−{acr(cur_neg)}) locked, roll until "
                            f"{' + '.join(want_acrs)}. Done."
                        )
                        steps.append(
                            f"Or swap the lock to {acr(held)}, roll until "
                            f"{acr(other)} + {harm}. Done."
                        )
                    else:
                        steps.append(
                            f"{lock_verb(held)}, roll until {acr(other)} + {harm}. Done."
                        )
                        steps.append(
                            f"Or lock the negative (−{acr(cur_neg)}), roll until "
                            f"{' + '.join(want_acrs)}. Done."
                        )
                elif matched:
                    held = pick_held(matched)
                    other = next(p for p in want_pos if p != held)
                    steps.append(
                        f"{lock_verb(held)}, roll until {acr(other)} or {harm} "
                        f"→ lock whichever shows first."
                    )
                    steps.append("Roll until the remaining one lands. Done.")
                elif neg_good_known:
                    steps.append(
                        f"{lock_verb(_NEG_LOCK)} to hold {pattern}, "
                        f"roll until {opts(want_acrs)}."
                    )
                    steps.append(
                        f"Keep the neg locked and roll until {' + '.join(want_acrs)}, "
                        f"or lock the positive you hit and roll until "
                        f"{other_phrase(want_acrs)} + {harm}. Done."
                    )
                else:
                    steps.append(neg_lock(opts(want_acrs)))
                    steps.append(
                        f"Lock it, roll until {other_phrase(want_acrs)} or {harm} "
                        f"→ lock whichever shows first."
                    )
                    steps.append("Roll until the remaining one lands. Done.")

    return [header, ""] + [f"{i}. {s}" for i, s in enumerate(steps, 1)]

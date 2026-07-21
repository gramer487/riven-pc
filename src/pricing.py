"""
Core pricing logic for the Riven Price Checker.

Pure logic module -- no CLI, no network I/O.
All data is passed in; all functions are importable and testable.
"""

import csv
import json
import os
import re
from typing import Optional

# ---------------------------------------------------------------------------
# Paths (relative to this file)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(ROOT, "data")
WEAPONS_PATH = os.path.join(DATA_DIR, "weapons.json")
ALIASES_PATH = os.path.join(DATA_DIR, "stat_aliases.json")
WEIGHTS_PATH = os.path.join(DATA_DIR, "stat_weights.json")
CSV_PATH = os.path.join(DATA_DIR, "Rolls & Resources - Rolls(1).csv")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_weapons() -> dict:
    return load_json(WEAPONS_PATH)


def load_aliases() -> dict[str, list[str]]:
    """API stat name → list of abbreviations (from stat_aliases.json)."""
    return load_json(ALIASES_PATH)


def load_weights() -> dict:
    return load_json(WEIGHTS_PATH)


# ---------------------------------------------------------------------------
# Reverse alias lookup: abbreviation → API stat name
# ---------------------------------------------------------------------------

def build_abbrev_map(aliases: dict[str, list[str]]) -> dict[str, str]:
    """Build a lookup from any abbreviation to its API stat name."""
    mapping: dict[str, str] = {}
    for api_name, abbrevs in aliases.items():
        # The API name itself is always a valid key
        mapping[api_name] = api_name
        mapping[api_name.lower()] = api_name
        for ab in abbrevs:
            ab_lower = ab.lower().strip()
            mapping[ab_lower] = api_name
    return mapping


# ---------------------------------------------------------------------------
# Weapon resolution
# ---------------------------------------------------------------------------

def resolve_weapon(query: str, weapons: dict) -> Optional[tuple[str, dict]]:
    """
    Find a weapon by any reasonable name.
    Returns (url_name, weapon_data) or None.
    """
    q = query.lower().strip()

    # Exact URL name match
    if q in weapons:
        return (q, weapons[q])

    # Case-insensitive URL name match
    for key, data in weapons.items():
        if key.lower() == q:
            return (key, data)

    # Display name match
    for key, data in weapons.items():
        if data.get("display", "").lower() == q:
            return (key, data)

    # Fuzzy: query contained in display name or URL name
    for key, data in weapons.items():
        if q in data.get("display", "").lower():
            return (key, data)
        if q in key.lower():
            return (key, data)

    return None


# ---------------------------------------------------------------------------
# Stat resolution
# ---------------------------------------------------------------------------

def resolve_stat(abbrev: str, abbrev_map: dict[str, str]) -> Optional[str]:
    """Resolve a single stat abbreviation or API name to the canonical API name."""
    return abbrev_map.get(abbrev.lower().strip())


def resolve_stats(
    abbrevs: list[str],
    abbrev_map: dict[str, str],
) -> list[dict]:
    """
    Resolve a list of stat abbreviations.
    Each input can be 'stat', 'stat=value', or 'stat:value'.
    Returns list of dicts with keys: input, api_name, value (float or None), error.
    """
    results = []
    for raw in abbrevs:
        # Split on '=' first, fall back to ':'
        if "=" in raw:
            parts = raw.split("=", 1)
        else:
            parts = raw.split(":", 1)
        abbr = parts[0].strip()
        value_str = parts[1].strip() if len(parts) > 1 else None

        api_name = resolve_stat(abbr, abbrev_map)

        entry = {
            "input": raw,
            "abbrev": abbr,
            "api_name": api_name,
            "value": None,
            "value_str": value_str,
            "error": None,
        }

        if api_name is None:
            entry["error"] = f"Unknown stat: '{abbr}'"
        else:
            if value_str is not None:
                try:
                    entry["value"] = float(value_str)
                except ValueError:
                    entry["error"] = f"Invalid value: '{value_str}'"

        results.append(entry)

    return results


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

def _clean_stat(token: str) -> str:
    """Remove parenthetical notes like (inc), (infl) and whitespace."""
    return re.sub(r"\([^)]*\)", "", token).strip()


def _is_notes_field(text: str) -> bool:
    """Heuristic: detect if a field looks like notes rather than stats."""
    t = text.strip()
    if not t:
        return False
    # Notes typically start with !!!, contain spaces in ways stats don't, etc.
    if t.startswith("!!!") or t.startswith("*"):
        return True
    # If it's long text with no / or > pattern, likely notes
    if len(t) > 30 and ">" not in t and "/" not in t:
        return True
    return False


def parse_csv_weapon(weapon_display: str, csv_path: str | None = None) -> dict | None:
    """
    Parse the CSV for a weapon's entry.

    The CSV uses commas as field delimiters. Stats within a tier are comma-separated
    (each stat occupies its own CSV field). The > symbol within a field marks a tier
    transition (e.g., "CC > FR / TOX" means CC is current tier, > transitions to
    next tier with FR and TOX).

    Continuation rows start with an empty first field (bare comma at line start).
    """
    if csv_path is None:
        csv_path = CSV_PATH

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=",")
        rows = list(reader)

    weapon_pattern = re.compile(r"^\[([^\]]+)\]")

    found_rows = []
    in_section = False

    for row in rows:
        if not row or all(c == "" for c in row):
            continue

        first_cell = row[0].strip()

        # Check if this is a weapon header
        match = weapon_pattern.match(first_cell)
        if match:
            if in_section:
                break
            weapon_name = match.group(1).strip()
            if weapon_name.lower() == weapon_display.lower():
                in_section = True
                found_rows.append([c.strip() for c in row])
            continue

        if in_section:
            found_rows.append([c.strip() for c in row])

    if not found_rows:
        return None

    parsed_rows = []

    for row in found_rows:
        # First cell is either [WeaponName] or empty (continuation)
        is_header = row[0].startswith("[") if row[0] else False
        fields = row[1:]  # drop the weapon name column

        # Extract stat fields and notes field
        stat_fields = []
        notes = ""
        for f in fields:
            if _is_notes_field(f):
                notes = f
                break  # everything after first notes field is notes
            stat_fields.append(f)

        # Parse stat fields into tiered structure
        # Each field may contain stats with optional > prefix
        tiers: list[list[str]] = []
        current_tier: list[str] = []

        for field in stat_fields:
            if not field:
                continue

            # This field may contain: "STAT", "STAT > STAT / STAT", "STAT > STAT"
            parts = [p.strip() for p in field.split(">")]

            for i, part in enumerate(parts):
                if not part:
                    continue
                if i == 0:
                    # First part: stats that continue current tier (or start a new one)
                    sub_stats = _parse_tier_list(part)
                    current_tier.extend(sub_stats)
                else:
                    # > marker: transition to new tier
                    if current_tier:
                        tiers.append(current_tier)
                        current_tier = []
                    sub_stats = _parse_tier_list(part)
                    current_tier.extend(sub_stats)

        # Don't forget the last tier
        if current_tier:
            tiers.append(current_tier)

        # Classify: first 3 tiers are positive (Best, Second, Third)
        # Any additional tiers are BestNegatives
        pos_tiers = tiers[:3]
        neg_tiers = tiers[3:]

        parsed = {
            "best_positives": pos_tiers[0] if len(pos_tiers) > 0 else [],
            "second_tier": pos_tiers[1] if len(pos_tiers) > 1 else [],
            "third_tier": pos_tiers[2] if len(pos_tiers) > 2 else [],
            "best_negatives": [s for tier in neg_tiers for s in tier],
            "best_negatives_tiers": neg_tiers,
            "notes": notes,
        }
        parsed_rows.append(parsed)

    if not parsed_rows:
        return None

    return {
        "weapon_display": weapon_display,
        "rows": parsed_rows,
        "all_best_positives": _unique([s for r in parsed_rows for s in r["best_positives"]]),
        "all_second_tier": _unique([s for r in parsed_rows for s in r["second_tier"]]),
        "all_third_tier": _unique([s for r in parsed_rows for s in r["third_tier"]]),
        "all_best_negatives": _unique([s for r in parsed_rows for s in r["best_negatives"]]),
        "all_best_negatives_tiers": _merge_tiers([r["best_negatives_tiers"] for r in parsed_rows]),
        "all_notes": " | ".join(r["notes"] for r in parsed_rows if r["notes"]),
    }


def _parse_tier_list(text: str) -> list[str]:
    """
    Parse a /-separated list of stat abbreviations within a single tier.
    'FR / TOX / DMG / SC' → ['FR', 'TOX', 'DMG', 'SC']
    """
    stats = []
    for part in text.split("/"):
        s = _clean_stat(part)
        if s:
            stats.append(s)
    return stats


def _unique(items: list[str]) -> list[str]:
    """Deduplicate while preserving order."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _merge_tiers(tier_lists: list[list[list[str]]]) -> list[list[str]]:
    """Merge tier lists from multiple rows, preserving first row's order."""
    # For simplicity: use the first non-empty tier list
    for tiers in tier_lists:
        if tiers:
            return tiers
    return []


# ---------------------------------------------------------------------------
# Trash test
# ---------------------------------------------------------------------------

def _stat_in_csv_tiers(api_name: str, csv_data: dict, abbrev_map: dict[str, str]) -> tuple[bool, str]:
    """
    Check if an API stat name appears in the CSV's tiers.
    Also checks via reverse abbreviation matching.
    Returns (found, tier_label).
    """
    # Get the abbreviations for this API name
    aliases_data = load_aliases()
    search_terms = {api_name.lower()}
    for ab in aliases_data.get(api_name, []):
        search_terms.add(ab.lower())

    for tier_name, tier_list in [
        ("Best Positive", csv_data.get("all_best_positives", [])),
        ("Second Tier", csv_data.get("all_second_tier", [])),
        ("Third Tier", csv_data.get("all_third_tier", [])),
    ]:
        for csv_stat in tier_list:
            csv_lower = csv_stat.lower()
            # Direct match or abbreviation match
            if csv_lower in search_terms:
                return (True, tier_name)
            # Check if csv_stat resolves to our api_name
            resolved = abbrev_map.get(csv_lower)
            if resolved == api_name:
                return (True, tier_name)

    return (False, "")


def _stat_in_csv_negatives(api_name: str, csv_data: dict, abbrev_map: dict[str, str]) -> tuple[bool, int | None]:
    """
    Check if an API stat name appears in the CSV's BestNegatives chain.
    Returns (found, tier_index) where tier_index is 0-based (0 = best tier).
    """
    aliases_data = load_aliases()
    search_terms = {api_name.lower()}
    for ab in aliases_data.get(api_name, []):
        search_terms.add(ab.lower())

    tiers = csv_data.get("all_best_negatives_tiers", [])
    for tier_idx, tier in enumerate(tiers):
        for neg_stat in tier:
            neg_lower = neg_stat.lower()
            if neg_lower in search_terms:
                return (True, tier_idx)
            resolved = abbrev_map.get(neg_lower)
            if resolved == api_name:
                return (True, tier_idx)

    return (False, None)


def trash_test(
    pos_api_names: list[str],
    neg_api_name: str | None,
    csv_data: dict | None,
    weights: dict,
    weapon_flags: list[str],
    abbrev_map: dict[str, str],
) -> tuple[bool, str]:
    """
    Run the trash test. Returns (passes, reason).
    """
    reasons = []

    # --- Positive check ---
    csv_pos_count = 0
    weight_pos_count = 0
    for api_name in pos_api_names:
        # CSV check
        in_csv, tier = _stat_in_csv_tiers(api_name, csv_data or {}, abbrev_map)
        if in_csv:
            csv_pos_count += 1
            reasons.append(f"{api_name} is {tier} in CSV")

        # Weight check (fallback)
        w = weights.get(api_name, {})
        pw = w.get("positive_weight", 0)
        if pw >= 5:
            weight_pos_count += 1
            if not in_csv:
                reasons.append(f"{api_name} has positive_weight={pw} (stat_weights fallback)")

    total_good = max(csv_pos_count, weight_pos_count)  # not strictly additive -- CSV-first
    # Actually count: if a stat is good in CSV, count it. If not in CSV but weight>=5, count it too.
    good_pos = 0
    for api_name in pos_api_names:
        in_csv, _ = _stat_in_csv_tiers(api_name, csv_data or {}, abbrev_map)
        w = weights.get(api_name, {})
        pw = w.get("positive_weight", 0)
        if in_csv or pw >= 5:
            good_pos += 1

    if good_pos < 2:
        return (False, f"Only {good_pos}/{len(pos_api_names)} positives are valuable - TRASH")

    # --- Negative check ---
    if neg_api_name is not None:
        w = weights.get(neg_api_name, {})
        harmless = w.get("harmless", False)
        neg_weight = w.get("negative_weight", 10)  # default to devastating if unknown

        in_csv_neg, neg_tier = _stat_in_csv_negatives(neg_api_name, csv_data or {}, abbrev_map)

        if in_csv_neg:
            reasons.append(f"-{neg_api_name} is in CSV BestNegatives (tier {neg_tier + 1})")
        elif harmless:
            reasons.append(f"-{neg_api_name} is harmless=true")
        elif neg_weight >= 8:
            return (False, f"-{neg_api_name} is devastating (negative_weight={neg_weight}) -- TRASH")
        else:
            reasons.append(f"-{neg_api_name}: negative_weight={neg_weight}, not in CSV -- marginal")

    reason_str = ". ".join(reasons) if reasons else "No specialized stats found"
    return (True, f"PASS -- {reason_str}")


# ---------------------------------------------------------------------------
# Acceptable negative pool
# ---------------------------------------------------------------------------

def build_neg_pool(
    csv_data: dict | None,
    weights: dict,
    abbrev_map: dict[str, str],
) -> set[str]:
    """
    Build the set of API stat names that are acceptable negatives.
    CSV BestNegatives ∪ harmless=true from stat_weights.json.
    """
    pool: set[str] = set()

    # From CSV BestNegatives
    if csv_data:
        for neg_abbrev in csv_data.get("all_best_negatives", []):
            resolved = abbrev_map.get(neg_abbrev.lower())
            if resolved:
                pool.add(resolved)

    # From stat_weights.json (harmless=true)
    for api_name, w in weights.items():
        if w.get("harmless", False):
            pool.add(api_name)

    return pool


# ---------------------------------------------------------------------------
# Anchor finding
# ---------------------------------------------------------------------------

def _get_negative_from_listing(listing: dict) -> str | None:
    """Extract the API stat name of the negative attribute from a listing."""
    attrs = listing.get("item", {}).get("attributes", [])
    for attr in attrs:
        if not attr.get("positive", True):
            return attr.get("url_name")
    return None


def find_anchor(
    listings: list[dict],
    neg_pool: set[str],
    our_has_negative: bool = False,
) -> tuple[dict | None, dict | None, str]:
    """
    Find the anchor listing from API results.
    Returns (anchor, fallback, note).

    Preference order:
    1. Same-pattern listing (has neg if we have neg, no neg if we have no neg)
       with negative in neg_pool
    2. Any listing with negative in neg_pool (or no negative)
    3. Cheapest overall listing
    """
    if not listings:
        return (None, None, "No listings found at all")

    cheapest_overall = listings[0]  # already sorted price_asc

    if our_has_negative:
        # Prefer listings WITH a negative (same 3+1- or 2+1- pattern)
        # First: negative in acceptable pool
        for listing in listings:
            neg = _get_negative_from_listing(listing)
            if neg is not None and neg in neg_pool:
                return (listing, cheapest_overall,
                        f"Anchor negative {neg} is in acceptable pool (same pattern)")
        # Second: any listing with a negative
        for listing in listings:
            neg = _get_negative_from_listing(listing)
            if neg is not None:
                return (listing, cheapest_overall,
                        f"Anchor has negative {neg} (not in pool, using as reference)")
        # Third: any listing
        neg = _get_negative_from_listing(cheapest_overall)
        neg_str = neg or "none"
        return (None, cheapest_overall,
                f"No same-pattern listing found; using cheapest overall (neg={neg_str})")
    else:
        # Prefer listings WITHOUT a negative (same 2+0- or 3+0- pattern)
        for listing in listings:
            neg = _get_negative_from_listing(listing)
            if neg is None:
                return (listing, cheapest_overall,
                        "Anchor has no negative stat (same pattern)")
        # Second: any listing with negative in pool
        for listing in listings:
            neg = _get_negative_from_listing(listing)
            if neg in neg_pool:
                return (listing, cheapest_overall,
                        f"Anchor negative {neg} is in acceptable pool (different pattern)")
        # Third: any listing
        neg = _get_negative_from_listing(cheapest_overall)
        neg_str = neg or "none"
        return (None, cheapest_overall,
                f"No same-pattern listing found; using cheapest overall (neg={neg_str})")


# ---------------------------------------------------------------------------
# Negative tier classification
# ---------------------------------------------------------------------------

def neg_tier_label(
    api_name: str | None,
    csv_data: dict | None,
    weights: dict,
    abbrev_map: dict[str, str],
) -> dict:
    """
    Classify a negative stat into a tier for comparison.
    Returns dict with:
      - tier_label: "T1", "T2", ..., "harmless", "mid", "devastating", "none"
      - tier_index: numeric (lower = better / more harmless)
      - source: "csv" or "weights"
    """
    if api_name is None:
        return {"tier_label": "none", "tier_index": -1, "source": "none",
                "note": "No negative stat (2+0- or 3+0- pattern)"}

    # Check CSV first
    if csv_data:
        tiers = csv_data.get("all_best_negatives_tiers", [])
        for tier_idx, tier in enumerate(tiers):
            for neg_stat in tier:
                resolved = abbrev_map.get(neg_stat.lower())
                if resolved == api_name:
                    return {
                        "tier_label": f"T{tier_idx + 1}",
                        "tier_index": tier_idx,
                        "source": "csv",
                        "note": f"CSV BestNegatives tier {tier_idx + 1}",
                    }

    # Fall back to stat_weights.json
    w = weights.get(api_name, {})
    harmless = w.get("harmless", False)
    neg_weight = w.get("negative_weight", 10)

    if harmless and neg_weight == 0:
        return {"tier_label": "harmless+", "tier_index": 0, "source": "weights",
                "note": "harmless=true, negative_weight=0"}
    elif harmless:
        # Any harmless stat is at most tier_index=1, regardless of neg_weight
        return {"tier_label": "harmless", "tier_index": 1, "source": "weights",
                "note": f"harmless=true, negative_weight={neg_weight}"}
    elif neg_weight <= 3:
        return {"tier_label": "low", "tier_index": 2, "source": "weights",
                "note": f"harmless=false, negative_weight={neg_weight}"}
    elif neg_weight <= 7:
        return {"tier_label": "mid", "tier_index": 3, "source": "weights",
                "note": f"negative_weight={neg_weight}"}
    else:
        return {"tier_label": "devastating", "tier_index": 4, "source": "weights",
                "note": f"negative_weight={neg_weight} -- devastating"}


# ---------------------------------------------------------------------------
# Negative tier adjustment
# ---------------------------------------------------------------------------

def neg_adjustment(
    our_neg: str | None,
    anchor_neg: str | None,
    csv_data: dict | None,
    weights: dict,
    abbrev_map: dict[str, str],
) -> dict:
    """
    Compare our negative against the anchor's negative.
    Returns dict with direction, tiers_gap, note.
    """
    our = neg_tier_label(our_neg, csv_data, weights, abbrev_map)
    anchor = neg_tier_label(anchor_neg, csv_data, weights, abbrev_map)

    # Handle "no negative" cases
    our_none = our["tier_index"] == -1
    anchor_none = anchor["tier_index"] == -1

    if our_none and anchor_none:
        return {
            "direction": "same",
            "tiers_gap": 0,
            "our_tier": our,
            "anchor_tier": anchor,
            "note": "Neither riven has a negative -- no adjustment",
        }

    if our_none:
        # We have no negative, anchor has one
        # This means we're in a weaker pattern (2+0- or 3+0-)
        # Having no negative at all is worse than having a harmless negative
        return {
            "direction": "discount",
            "tiers_gap": 1,
            "our_tier": our,
            "anchor_tier": anchor,
            "note": "Our riven has no negative; missing bonus_malus multiplier vs anchor",
        }

    if anchor_none:
        # We have a negative, anchor doesn't
        # Having a (harmless) negative is better than none (enables better multiplier)
        return {
            "direction": "premium",
            "tiers_gap": 2,
            "our_tier": our,
            "anchor_tier": anchor,
            "note": "Anchor has no negative; our negative enables better bonus_malus multiplier",
        }

    gap = anchor["tier_index"] - our["tier_index"]
    # Positive gap: our negative is better (lower tier_index) → premium
    # Negative gap: our negative is worse → discount

    if gap > 0:
        direction = "premium"
    elif gap < 0:
        direction = "discount"
    else:
        direction = "same"

    return {
        "direction": direction,
        "tiers_gap": abs(gap),
        "our_tier": our,
        "anchor_tier": anchor,
        "note": f"Our: {our['tier_label']} ({our['note']}) vs Anchor: {anchor['tier_label']} ({anchor['note']})",
    }


# ---------------------------------------------------------------------------
# Price estimation
# ---------------------------------------------------------------------------

# Per-tier adjustment percentages (approximate, to be empirically validated)
# These are conservative defaults -- meta weapons get larger adjustments
TIER_PREMIUM_PCT = 15   # % added per tier when our negative is better
TIER_DISCOUNT_PCT = 12  # % subtracted per tier when our negative is worse


def estimate_price(
    anchor_price: float,
    our_neg: str | None,
    anchor_neg: str | None,
    csv_data: dict | None,
    weights: dict,
    abbrev_map: dict[str, str],
    trash_price: float | None = None,
    is_fallback_anchor: bool = False,
) -> dict:
    """
    Produce a price estimate range.
    Returns dict with low, high, confidence, anchor_price, adjustment_note.
    """
    adj = neg_adjustment(our_neg, anchor_neg, csv_data, weights, abbrev_map)

    confidence = "medium"
    note_parts = [adj["note"]]

    if is_fallback_anchor:
        confidence = "low"
        note_parts.append("Fallback anchor used -- higher uncertainty")

    if adj["tiers_gap"] == 0 and adj["direction"] != "none":
        # Same tier -- small adjustment possible for exact ranking within tier
        multiplier = 1.0
        note_parts.append("Same tier -- no adjustment")
    elif adj["direction"] == "premium":
        multiplier = 1.0 + (adj["tiers_gap"] * TIER_PREMIUM_PCT / 100)
        note_parts.append(f"+{TIER_PREMIUM_PCT}% x {adj['tiers_gap']} tiers = {multiplier:.2f}x")
    elif adj["direction"] == "discount":
        multiplier = 1.0 - (adj["tiers_gap"] * TIER_DISCOUNT_PCT / 100)
        note_parts.append(f"-{TIER_DISCOUNT_PCT}% x {adj['tiers_gap']} tiers = {multiplier:.2f}x")
    elif adj["direction"] == "none":
        # Both rivens have no negative (same pattern)
        multiplier = 1.0
        note_parts.append("Neither has a negative -- direct comparison")
    elif adj["direction"] == "same":
        multiplier = 1.0
        note_parts.append("Same tier -- no adjustment")
    else:
        multiplier = 1.0

    adjusted = anchor_price * multiplier

    # Range: ±15% for medium confidence, ±25% for low
    spread = 0.25 if confidence == "low" else 0.15

    low = round(adjusted * (1 - spread))
    high = round(adjusted * (1 + spread))

    return {
        "low": low,
        "high": high,
        "adjusted": round(adjusted),
        "anchor_price": anchor_price,
        "multiplier": round(multiplier, 3),
        "confidence": confidence,
        "note": " | ".join(note_parts),
        "tier_details": {
            "our_neg": adj.get("our_tier"),
            "anchor_neg": adj.get("anchor_tier"),
            "direction": adj["direction"],
            "tiers_gap": adj["tiers_gap"],
        },
    }

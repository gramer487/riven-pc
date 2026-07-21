"""
Riven Price Checker -- CLI Tool

Usage (positional -- quick):
  python src/price_checker.py okina elec rng
  python src/price_checker.py okina cd=120.3 range=3.4 speed=69.3 -punc=93.2 rolls=3
  python src/price_checker.py paris cc sc -punc
  python src/price_checker.py burston cc:187.5 cd:132.1 ms:143.4 -slash:62.3 -v

Usage (flags -- explicit):
  python src/price_checker.py -w okina -p elec -p rng
  python src/price_checker.py -w ballistica -p cd -p ms -p tox -n punc

Rules (positional mode):
  - First arg is the weapon name
  - Next 2-3 args are positive stats   (stat, stat=value, or stat:value)
  - Negative stat is prefixed with '-'  (-stat, -stat=value, or -stat:value)
  - Trailing rolls=N gives re-roll count
  - No '-' prefix = no negative (all stats are positive)
"""

import argparse
import json
import sys
import os
from typing import Optional

# Add src to path for sibling imports
sys.path.insert(0, os.path.dirname(__file__))
import requests

from pricing import (
    load_weapons,
    load_aliases,
    load_weights,
    build_abbrev_map,
    resolve_weapon,
    resolve_stats,
    parse_csv_weapon,
    trash_test,
    build_neg_pool,
    find_anchor,
    neg_tier_label,
    neg_adjustment,
    estimate_price,
)
from grading import load_dispo, calculate_all_grades

API_BASE = "https://api.warframe.market/v1"


# ---------------------------------------------------------------------------
# API search
# ---------------------------------------------------------------------------

def search_api(
    weapon_url_name: str,
    positive_stats: list[str],
    has_negative: bool | None = None,
) -> dict | None:
    """
    Search warframe.market for riven auctions matching weapon + positive stats.

    Stat names from stat_aliases.json already contain URL-encoded characters
    (e.g. fire_rate_%2F_attack_speed). We build the URL manually to avoid
    double-encoding by the requests library.

    If has_negative is True, adds negative_stats=has to filter to rivens
    with a negative (same pattern matching).
    """
    # Build positive_stats as comma-separated string (NOT URL-encoded commas)
    pos_str = ",".join(positive_stats)

    url = (
        f"{API_BASE}/auctions/search"
        f"?type=riven"
        f"&sort_by=price_asc"
        f"&weapon_url_name={weapon_url_name}"
        f"&positive_stats={pos_str}"
    )

    if has_negative:
        url += "&negative_stats=has"

    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        print(f"  [!] API error: {e}")
        return None


def extract_listings(api_response: dict | None) -> list[dict]:
    """Extract auction listings from API response."""
    if api_response is None:
        return []
    return api_response.get("payload", {}).get("auctions", [])


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _fmt_stat(entry: dict) -> str:
    """Format a resolved stat for display."""
    name = (entry["api_name"] or entry["abbrev"]).replace("_%2F_", "/")
    if entry["value"] is not None:
        return f"{name}={entry['value']}"
    return name


def _pattern_str(pos_count: int, neg: str | None) -> str:
    if neg:
        return f"{pos_count}+1-"
    return f"{pos_count}+0-"


def print_verbose(
    weapon_data: dict,
    url_name: str,
    pos_entries: list[dict],
    neg_entry: dict | None,
    csv_data: dict | None,
    weights: dict,
    trash_price: dict | None,
    neg_pool: set[str],
    anchor: dict | None,
    fallback: dict | None,
    anchor_note: str,
    estimate: dict,
    is_fallback: bool,
    rolls: int | None = None,
    grade_result: dict | None = None,
):
    """Print detailed human-readable output."""
    w = weapon_data
    print()
    print(f"{'='*60}")
    print(f"  Weapon: {w['display']} ({w['type']}, {w.get('subclass', '')})")
    if w.get("flags"):
        print(f"  Flags:  {', '.join(w['flags'])}")
    if w.get("variants"):
        print(f"  Variants (merged): {', '.join(w['variants'])}")
    print(f"  URL:    {url_name}")
    print()

    pos_names = [_fmt_stat(e) for e in pos_entries]
    neg_name = _fmt_stat(neg_entry) if neg_entry else "(none)"
    print(f"  Positives: {', '.join(pos_names)}")
    print(f"  Negative:  {neg_name}")
    print(f"  Pattern:   {_pattern_str(len(pos_entries), neg_entry['api_name'] if neg_entry else None)}")
    if rolls is not None:
        print(f"  Re-rolls:  {rolls}")
    if grade_result and grade_result.get("dispo"):
        print(f"  Dispo:     {grade_result['dispo']} (type: {grade_result['weapon_type']})")
    print()

    # Grades
    if grade_result and grade_result.get("grades") and any(g is not None for g in grade_result["grades"]):
        print(f"  Grades:")
        for i, g in enumerate(grade_result["grades"]):
            if g is None:
                continue
            stat_name = g["stat"].replace("_%2F_", "/")
            sign = "+" if g["grade_pct"] is not None and g["grade_pct"] >= 0 else ""
            pct_str = f"{sign}{g['grade_pct']}%" if g["grade_pct"] is not None else "?"
            letter = g["grade_letter"] or "?"
            details = []
            if g.get("base_value"):
                details.append(f"base: {g['base_value']}")
            if g.get("bonus_malus"):
                details.append(f"mult: {g['bonus_malus']}")
            detail_str = f"  [{', '.join(details)}]" if details else ""
            print(f"    {stat_name}={g['value']} -> {letter} ({pct_str}){detail_str}")
        if grade_result.get("error"):
            print(f"    (!) {grade_result['error']}")
        print()

    # CSV data
    if csv_data:
        for i, row in enumerate(csv_data["rows"]):
            label = "Base Roll" if i == 0 else f"Alt Build {i}"
            if row["best_positives"]:
                print(f"  [{label}] Best Positives:  {', '.join(row['best_positives'])}")
            if row["second_tier"]:
                print(f"  [{label}] Second Tier:     {' / '.join(row['second_tier'])}")
            if row["third_tier"]:
                print(f"  [{label}] Third Tier:      {' / '.join(row['third_tier'])}")
            if row["best_negatives"]:
                tiers_str = " > ".join("/".join(t) for t in row["best_negatives_tiers"])
                print(f"  [{label}] Best Negatives:  {tiers_str}")
            if row["notes"]:
                print(f"  [{label}] Notes:          {row['notes']}")
    else:
        print("  CSV:  (not found -- using stat_weights.json only)")
    print()

    # Trash test
    neg_api = neg_entry["api_name"] if neg_entry else None
    pos_apis = [e["api_name"] for e in pos_entries if e["api_name"]]
    passes, reason = trash_test(
        pos_apis, neg_api, csv_data, weights, w.get("flags", []),
        build_abbrev_map(load_aliases()),
    )
    print(f"  Trash Test: {reason}")
    if not passes:
        print(f"  RESULT: TRASH PRICE")
        if trash_price and trash_price.get("avg_price"):
            print(f"  Trash price: {trash_price['avg_price']:.0f}p (from database)")
        print(f"{'='*60}\n")
        return
    print()

    # Trash price
    if trash_price and trash_price.get("avg_price"):
        print(f"  Trash Price (DB): {trash_price['avg_price']:.0f}p "
              f"(n={trash_price.get('sample_count', 0)})")

    # Acceptable negative pool
    print(f"  Acceptable Negative Pool ({len(neg_pool)} stats): "
          f"{', '.join(sorted(neg_pool))}")
    print()

    # Anchor
    print(f"  Anchor Search: {anchor_note}")
    if anchor:
        a_price = anchor.get("buyout_price") or anchor.get("starting_price", 0)
        a_neg = _get_neg_display(anchor)
        a_rolls = anchor.get("item", {}).get("re_rolls", "?")
        a_owner = anchor.get("owner", {}).get("status", "?")
        print(f"  Anchor: {a_price}p  neg={a_neg}  re_rolls={a_rolls}  owner={a_owner}")
    elif fallback:
        f_price = fallback.get("buyout_price") or fallback.get("starting_price", 0)
        f_neg = _get_neg_display(fallback)
        print(f"  Fallback: {f_price}p  neg={f_neg}  (no acceptable negative found)")
    print()

    # Negative tier comparison
    anchor_neg_api = _get_negative_from_listing(anchor) if anchor else (
        _get_negative_from_listing(fallback) if fallback else None
    )
    abbrev_map = build_abbrev_map(load_aliases())

    our_tier = neg_tier_label(neg_api, csv_data, weights, abbrev_map)
    anchor_tier = neg_tier_label(anchor_neg_api, csv_data, weights, abbrev_map)
    print(f"  Our Negative Tier:    {our_tier['tier_label']} ({our_tier['note']})")
    print(f"  Anchor Negative Tier: {anchor_tier['tier_label']} ({anchor_tier['note']})")
    print()

    # Estimate
    print(f"  {'-'*56}")
    print(f"  ESTIMATE: {estimate['low']}p - {estimate['high']}p")
    print(f"  Adjusted: {estimate['adjusted']}p  (anchor x {estimate['multiplier']})")
    print(f"  Confidence: {estimate['confidence']}")
    print(f"  Note: {estimate['note']}")
    print(f"  {'='*60}\n")


def print_json_output(
    weapon_data: dict,
    url_name: str,
    pos_entries: list[dict],
    neg_entry: dict | None,
    estimate: dict,
    trash_price: dict | None,
    anchor_price: float | None,
    confidence: str,
    rolls: int | None = None,
    grade_result: dict | None = None,
):
    """Print machine-readable JSON output."""
    output = {
        "weapon": weapon_data["display"],
        "url_name": url_name,
        "type": weapon_data["type"],
        "subclass": weapon_data.get("subclass", ""),
        "flags": weapon_data.get("flags", []),
        "positives": [
            {"api_name": e["api_name"], "value": e["value"], "input": e["input"]}
            for e in pos_entries
        ],
        "negative": (
            {"api_name": neg_entry["api_name"], "value": neg_entry["value"], "input": neg_entry["input"]}
            if neg_entry else None
        ),
        "re_rolls": rolls,
        "grades": _build_grades_json(grade_result),
        "estimate": {
            "low": estimate["low"],
            "high": estimate["high"],
            "adjusted": estimate["adjusted"],
            "anchor_price": estimate["anchor_price"],
            "multiplier": estimate["multiplier"],
            "confidence": estimate["confidence"],
        },
        "trash_price": trash_price["avg_price"] if trash_price else None,
        "note": estimate["note"],
    }
    print(json.dumps(output, indent=2))


def _build_grades_json(grade_result: dict | None) -> dict | None:
    """Build serializable grades dict for JSON output."""
    if not grade_result:
        return None
    grades_out = {
        "dispo": grade_result["dispo"],
        "weapon_type": grade_result["weapon_type"],
        "error": grade_result["error"],
        "stats": [],
    }
    for g in (grade_result["grades"] or []):
        if g is None:
            grades_out["stats"].append(None)
        else:
            grades_out["stats"].append({
                "stat": g["stat"],
                "value": g["value"],
                "positive": g["positive"],
                "grade_pct": g["grade_pct"],
                "grade_letter": g["grade_letter"],
                "base_value": g["base_value"],
                "bonus_malus": g["bonus_malus"],
            })
    return grades_out


def _get_negative_from_listing(listing: dict) -> str | None:
    """Extract the API stat name of the negative attribute from a listing."""
    attrs = listing.get("item", {}).get("attributes", [])
    for attr in attrs:
        if not attr.get("positive", True):
            return attr.get("url_name")
    return None


def _get_neg_display(listing: dict) -> str:
    """Get display string for the negative stat in a listing."""
    neg = _get_negative_from_listing(listing)
    if neg is None:
        return "none"
    # Also get the value
    attrs = listing.get("item", {}).get("attributes", [])
    for attr in attrs:
        if attr.get("url_name") == neg:
            val = attr.get("value", "")
            return f"{neg}={val}"
    return neg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_positional(raw_args: list[str]) -> argparse.Namespace:
    """
    Parse positional args:
      weapon pos1[=val] pos2[=val] [pos3[=val]] [-neg[=val]] [rolls=N] [-v] [--json]

    Stats prefixed with '-' are the negative (e.g. -punc or -punc=93.2).
    Without '-' prefix, all stats are treated as positive (no negative).
    Only one negative is allowed.
    """
    args = argparse.Namespace(
        weapon=None, positives=[], negative=None, rolls=None,
        verbose=False, json=False,
    )

    i = 0

    while i < len(raw_args):
        a = raw_args[i]
        if a in ("-v", "--verbose"):
            args.verbose = True
        elif a == "--json":
            args.json = True
        elif a.startswith("rolls="):
            try:
                args.rolls = int(a.split("=", 1)[1])
            except ValueError:
                print(f"Error: Invalid rolls value: '{a}'")
                sys.exit(1)
        elif args.weapon is None:
            args.weapon = a
        elif a.startswith("-") and not a.startswith("--"):
            # Negative stat: strip leading '-' (e.g. -punc -> punc, -punc=93.2 -> punc=93.2)
            stat = a[1:]
            if args.negative is not None:
                print(f"Error: Only one negative stat allowed. Already have: '{args.negative}'")
                sys.exit(1)
            args.negative = stat
        else:
            args.positives.append(a)
        i += 1

    if args.weapon is None:
        _print_usage()
        sys.exit(1)

    if len(args.positives) < 2:
        print("Error: At least 2 positive stats required")
        sys.exit(1)
    if len(args.positives) > 3:
        print("Error: At most 3 positive stats allowed")
        sys.exit(1)

    return args


def _parse_flags(raw: list[str]) -> argparse.Namespace:
    """Parse old-style -w/-p/-n flags (backward compatible)."""
    parser = argparse.ArgumentParser(
        description="Riven Price Checker",
    )
    parser.add_argument("-w", "--weapon", required=True)
    parser.add_argument("-p", "--pos", action="append", dest="positives", required=True)
    parser.add_argument("-n", "--neg", dest="negative", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--rolls", type=int, default=None)
    return parser.parse_args(raw)


def _print_usage():
    print(__doc__)
    print("Examples:")
    print("  python src/price_checker.py okina elec rng")
    print("  python src/price_checker.py okina cd=120.3 range=3.4 speed=69.3 -punc=93.2 rolls=3")
    print("  python src/price_checker.py paris cc sc -punc -v")
    print("  python src/price_checker.py burston cc:187.5 cd:132.1 ms:143.4 -slash:62.3 --json")
    print()
    print("Use -w/-p/-n flags for explicit mode:")
    print("  python src/price_checker.py -w burston -p cc -p cd -p ms -n slash -v")


def _print_verbose_ml(display, url_name, pos_entries, neg_entry, pos_apis,
                      neg_api, rolls, pat, grade_result, prediction):
    """Simplified verbose output for ML inference mode."""
    print(f"  Weapon: {display} ({url_name})")
    print(f"  Pattern: {pat}  |  Re-rolls: {rolls}")
    if grade_result.get("dispo"):
        print(f"  Disposition: {grade_result['dispo']}  |  Type: {grade_result['weapon_type']}")
    via = prediction.get("via", "model")
    if via != "model":
        print(f"  Price: {prediction['price']:,}p  [{via}]")
    else:
        print(f"  Price: {prediction['price']:,}p  ({prediction['confidence_low']:,} - {prediction['confidence_high']:,})")
    print(f"  Model: R²={0.64}, MAE={1140}p, 66% within ±50%")


def main():
    # --- Parse args ---
    raw = sys.argv[1:]

    # No args or help flag -> usage
    if not raw or raw[0] in ("-h", "--help"):
        _print_usage()
        sys.exit(0)

    # Backward-compatible flag mode: any arg starts with -w or -p or -n
    if any(a in ("-w", "--weapon", "-p", "--pos", "-n", "--neg") for a in raw):
        args = _parse_flags(raw)
    else:
        args = _parse_positional(raw)

    # --- Load data ---
    weapons = load_weapons()
    aliases = load_aliases()
    weights = load_weights()
    dispo_data = load_dispo()
    abbrev_map = build_abbrev_map(aliases)

    # --- Resolve weapon ---
    result = resolve_weapon(args.weapon, weapons)
    if result is None:
        print(f"Error: Could not find weapon matching '{args.weapon}'")
        print("Try the display name (e.g. 'Kuva Bramma') or URL name (e.g. 'torid')")
        sys.exit(1)

    url_name, weapon_data = result

    # --- Resolve stats ---
    pos_entries = resolve_stats(args.positives, abbrev_map)
    neg_entry = resolve_stats([args.negative], abbrev_map)[0] if args.negative else None

    # Check for errors
    errors = [e for e in pos_entries if e["error"]]
    if neg_entry and neg_entry["error"]:
        errors.append(neg_entry)
    if errors:
        for e in errors:
            print(f"Error: {e['error']} (input: '{e['input']}')")
        sys.exit(1)

    pos_apis = [e["api_name"] for e in pos_entries if e["api_name"]]
    neg_api = neg_entry["api_name"] if neg_entry and neg_entry["api_name"] else None

    if len(pos_apis) < 2:
        print("Error: At least 2 positive stats are required")
        sys.exit(1)
    if len(pos_apis) > 3:
        print("Error: At most 3 positive stats allowed")
        sys.exit(1)

    # --- Grade calculation ---
    grade_result = calculate_all_grades(url_name, pos_entries, neg_entry, dispo_data)

    # --- Model inference ---
    from inference import predict_price

    prediction = predict_price(
        weapon=url_name,
        pos_entries=pos_entries,
        neg_entry=neg_entry,
        rolls=args.rolls,
        rank=args.rank if hasattr(args, 'rank') else 8,
    )

    # --- Output ---
    pat = _pattern_str(len(pos_apis), neg_api)
    price = prediction["price"]
    low = prediction["confidence_low"]
    high = prediction["confidence_high"]

    if args.json:
        output = {
            "weapon": weapon_data["display"],
            "url_name": url_name,
            "pattern": pat,
            "re_rolls": args.rolls,
            "stats": [e["api_name"] for e in pos_entries if e["api_name"]],
            "negative": neg_api,
            "grades": _build_grades_json(grade_result),
            "via": prediction.get("via", "model"),
            "estimate": {
                "price": price,
                "low": low,
                "high": high,
            },
            "model_metrics": {
                "r2": 0.64,
                "mae": 1140,
                "within_50pct": 66,
            },
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"\n  {weapon_data['display']} | {' '.join(pos_apis)} | {pat}")
        if args.rolls:
            print(f"  Re-rolls: {args.rolls}")
        print(f"  PRICE: {price:,}p  (range: {low:,} - {high:,})  [{prediction.get('via', 'model')}]")
        if args.verbose:
            _print_verbose_ml(weapon_data["display"], url_name, pos_entries,
                              neg_entry, pos_apis, neg_api, args.rolls,
                              pat, grade_result, prediction)
        print()

    # Print grades if verbose
    if args.verbose and not args.json:
        if grade_result.get("grades"):
            print("\n  Grades:")
            for g in grade_result["grades"]:
                if g is None:
                    continue
                gdir = "+" if (g.get("grade_pct") or 0) >= 0 else ""
                pn = "+" if g.get("positive") else "-"
                print(f"    {pn}{g['stat']}: {g['value']} -> {g['grade_letter']} ({gdir}{g['grade_pct']}%)")


if __name__ == "__main__":
    main()

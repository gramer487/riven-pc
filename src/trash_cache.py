"""
Fetch and cache weapon-specific trash prices from warframe.market API.

The trash price is the cheapest online listing for an unrolled/no-stat
riven of a given weapon — the market floor. Used as a dynamic price floor
so even bad rivens get "trash + stat bonus" instead of a flat 10p.
"""

import json
import time
from pathlib import Path
from typing import Optional, Tuple

import requests

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
CACHE_PATH = DATA_DIR / "trash_cache.json"

API_BASE = "https://api.warframe.market/v1"
CACHE_TTL = 48 * 3600  # 48 hours — trash prices don't move fast
SAMPLES = 3            # average cheapest N online listings
REQUEST_TIMEOUT = 15   # seconds
RATE_LIMIT = 6.1       # seconds between API calls (rate limit: 10/min = 1/6s)

# Module-level rate limiter — tracks last call time
_last_api_call: float = 0.0


def _rate_limit():
    """Sleep if needed to respect the API rate limit."""
    global _last_api_call
    now = time.time()
    wait = RATE_LIMIT - (now - _last_api_call)
    if wait > 0:
        time.sleep(wait)
    _last_api_call = time.time()


def _load_cache() -> dict:
    """Load the cache file, or return empty dict."""
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_cache(cache: dict):
    """Write cache to disk."""
    DATA_DIR.mkdir(exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def _fetch_from_api(weapon_url: str) -> Optional[int]:
    """Hit warframe.market API for the cheapest online listings.

    Returns the average buyout price of the cheapest online/ingame
    listings, or None if the API fails or no listings exist.
    """
    url = f"{API_BASE}/auctions/search"
    params = {
        "type": "riven",
        "weapon_url_name": weapon_url,
        "sort_by": "price_asc",
    }

    _rate_limit()

    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None

        data = resp.json()
        auctions = data.get("payload", {}).get("auctions", [])
    except (requests.RequestException, ValueError):
        return None

    # Filter to online/ingame sellers only
    online = [
        a for a in auctions
        if a.get("owner", {}).get("status", "").lower() in {"ingame", "online"}
        and a.get("visible", True)
        and not a.get("closed", False)
    ]

    # Fall back to all visible if no online sellers
    if not online:
        online = [
            a for a in auctions
            if a.get("visible", True) and not a.get("closed", False)
        ]

    if not online:
        return None

    # Average first N
    samples = online[:SAMPLES]
    prices = [
        s.get("buyout_price") or s.get("starting_price", 0)
        for s in samples
    ]
    prices = [p for p in prices if p is not None and p > 0]

    if not prices:
        return None

    return round(sum(prices) / len(prices))


def get_trash_floor(weapon_url: str) -> Tuple[int, bool]:
    """Get the trash floor price for a weapon.

    Returns (price_platinum, is_from_cache).
    Caches for CACHE_TTL seconds. Fetches from API on cache miss.
    Never returns less than 5.
    """
    cache = _load_cache()
    entry = cache.get(weapon_url)
    now = time.time()

    if entry and (now - entry.get("ts", 0)) < CACHE_TTL:
        price = entry.get("price", 10)
        return max(5, price), True

    # Fetch from API
    price = _fetch_from_api(weapon_url)

    if price is not None:
        cache[weapon_url] = {"price": price, "ts": now}
        _save_cache(cache)
        return max(5, price), False
    elif entry:
        # API failed but we have a stale cache — use it
        return max(5, entry.get("price", 10)), True
    else:
        # No cache, API failed — return a conservative default
        return 10, False


def prefetch_trash_prices(weapons: list[str]):
    """Warm the cache for a list of weapon URL names.

    Fetches sequentially with a small delay to be polite to the API.
    Prints progress. Does not re-fetch weapons already cached.
    """
    cache = _load_cache()
    now = time.time()
    fresh = {w for w, e in cache.items() if (now - e.get("ts", 0)) < CACHE_TTL}

    to_fetch = [w for w in weapons if w not in fresh]
    if not to_fetch:
        print("All trash prices already fresh in cache.")
        return

    print(f"Fetching trash prices for {len(to_fetch)} weapons...")
    fetched = 0
    for i, weapon in enumerate(to_fetch):
        price = _fetch_from_api(weapon)
        if price is not None:
            cache[weapon] = {"price": price, "ts": now}
            fetched += 1
        if i > 0 and i % 10 == 0:
            print(f"  {i}/{len(to_fetch)} ({fetched} fetched)")

    _save_cache(cache)
    print(f"  Done. {fetched}/{len(to_fetch)} fetched successfully.")

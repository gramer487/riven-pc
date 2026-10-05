"""Underframe.site game-data integration.

Fetches the site's public /api/data bundle (weapons, mods, dispositions,
trusted builds, riven stat tables) and provides a default build loadout
per weapon: the community's trusted build when one exists, otherwise a
heuristic meta-template generated from the weapon's own stats.

Builds use the site's format: {"itemName": ..., "type": ..., "mods":
[{"name": ..., "rank": ...}, ...]} so they can be fed back into a DPS
simulation unchanged.
"""

import json
import logging
import sqlite3
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_FILE = DATA_DIR / "underframe_data.json"
BUILD_DB = DATA_DIR / "builds.db"
CACHE_TTL = 86400  # 24 hours

DATA_URL = "https://www.underframe.site/api/data"
VERSION_URL = "https://www.underframe.site/api/version"

MAX_SLOTS = 8
CRIT_THRESHOLD = 20.0
STATUS_THRESHOLD = 15.0
HUNTER_MUNITIONS_THRESHOLD = 25.0

BUILD_TYPES = {"Primary", "Secondary", "Melee", "Archgun"}

_data: dict | None = None
_imported_cache: tuple | None = None  # (builds.db mtime, weapon -> builds)


def _fetch_json(url: str, cache_path: Path, ttl: int = CACHE_TTL) -> dict:
    """Fetch JSON from URL, caching to disk with TTL."""
    if cache_path.exists():
        age = time.time() - cache_path.stat().st_mtime
        if age < ttl:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

    logger.info("Fetching %s ...", url.rsplit("/", 1)[-1])
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    return data


def get_data(force_refresh: bool = False) -> dict:
    """Return the cached /api/data bundle, fetching it if needed."""
    global _data
    if _data is None:
        try:
            _data = _fetch_json(DATA_URL, CACHE_FILE, ttl=0 if force_refresh else CACHE_TTL)
        except Exception:
            logger.warning("Failed to fetch underframe data", exc_info=True)
            if CACHE_FILE.exists():
                with open(CACHE_FILE, "r", encoding="utf-8") as f:
                    _data = json.load(f)
            else:
                raise
    return _data


def _mod_db() -> dict[str, dict]:
    """Lazily build a {Local Name: mod} map from the bundle."""
    db = getattr(_mod_db, "_cache", None)
    if db is None:
        db = {m["Local Name"]: m for m in get_data().get("mods", [])}
        _mod_db._cache = db
    return db


def _pick(names: list[str]) -> dict | None:
    """Return {"name", "rank"} for the first existing mod, else None."""
    db = _mod_db()
    for name in names:
        mod = db.get(name)
        if mod is None:
            continue
        return {"name": name, "rank": int(mod.get("Fusion Limit") or 0)}
    return None


def _pick_best(preferred: str, fallbacks: list[str]) -> dict | None:
    """Preferred mod if it exists, else the first fallback that exists."""
    return _pick([preferred] + fallbacks)


def _base_mode(weapon: dict) -> dict:
    """The fire mode stats to key the heuristic on."""
    for mode in weapon.get("fire_modes", []):
        if mode.get("mode_name") == "Normal Attack":
            return mode
    for mode in weapon.get("fire_modes", []):
        if isinstance(mode.get("base_damage"), (int, float)):
            return mode
    return {}


def _generate_mods(weapon: dict) -> list[dict]:
    """Heuristic meta-template mods for a weapon with no trusted build."""
    wtype = weapon.get("type")
    subtype = weapon.get("subtype", "")
    mode = _base_mode(weapon)
    cc = float(mode.get("crit_chance") or 0)
    sc = float(mode.get("status_chance") or 0)
    crit_path = cc >= CRIT_THRESHOLD
    status_path = sc >= STATUS_THRESHOLD

    picks: list[dict | None] = []

    if wtype == "Primary":
        shotgun = subtype == "Shotgun"
        picks.append(
            _pick_best("Primed Point Blank", ["Point Blank"]) if shotgun else _pick(["Serration"])
        )
        picks.append(_pick(["Hell's Chamber"]) if shotgun else _pick_best("Galvanized Chamber", ["Split Chamber"]))
        if crit_path:
            picks.append(_pick(["Blunderbuss"]) if shotgun else _pick(["Point Strike"]))
            picks.append(_pick_best("Primed Ravage", ["Ravage"]) if shotgun else _pick(["Vital Sense"]))
        if status_path:
            picks.append(_pick(["Toxic Barrage"]) if shotgun else _pick(["Malignant Force"]))
            picks.append(_pick(["Frigid Blast"]) if shotgun else _pick(["Rime Rounds"]))
        else:
            picks.append(_pick(["Contagious Spread"]) if shotgun else _pick(["Infected Clip"]))
            picks.append(_pick(["Chilling Grasp"]) if shotgun else _pick(["Cryo Rounds"]))
        picks.append(_pick(["Chilling Reload"]) if shotgun else _pick(["Shred"]))
        if not shotgun and cc >= HUNTER_MUNITIONS_THRESHOLD:
            picks.append(_pick(["Hunter Munitions"]))

    elif wtype == "Secondary":
        picks.append(_pick(["Hornet Strike"]))
        picks.append(_pick(["Barrel Diffusion"]))
        picks.append(_pick(["Lethal Torrent"]))
        if crit_path:
            picks.append(_pick_best("Primed Pistol Gambit", ["Pistol Gambit"]))
            picks.append(_pick_best("Primed Target Cracker", ["Target Cracker"]))
        if status_path:
            picks.append(_pick(["Pistol Pestilence"]))
            picks.append(_pick(["Frostbite"]))
        else:
            picks.append(_pick(["Pathogen Rounds"]))
            picks.append(_pick(["Deep Freeze"]))
        picks.append(_pick(["Gunslinger"]))

    elif wtype == "Melee":
        picks.append(_pick(["Condition Overload"]))
        if crit_path:
            picks.append(_pick(["Blood Rush"]))
            picks.append(_pick(["Organ Shatter"]))
        if status_path:
            picks.append(_pick(["Weeping Wounds"]))
            picks.append(_pick(["Virulent Scourge"]))
            picks.append(_pick(["Vicious Frost"]))
        else:
            picks.append(_pick(["Fever Strike"]))
            picks.append(_pick(["North Wind"]))
        picks.append(_pick_best("Berserker Fury", ["Primed Fury", "Fury"]))
        picks.append(_pick_best("Primed Reach", ["Reach"]))

    elif wtype == "Archgun":
        picks.append(_pick(["Rubedo-Lined Barrel"]))
        picks.append(_pick(["Dual Rounds"]))
        if crit_path:
            picks.append(_pick(["Critical Focus"]))
            picks.append(_pick(["Hollowed Bullets"]))
        if status_path:
            picks.append(_pick(["Magma Chamber"]))
        picks.append(_pick(["Combustion Rounds"]))
        picks.append(_pick(["Polar Magazine"]))

    else:
        return []

    return [p for p in picks if p is not None][:MAX_SLOTS]


_VARIANT_PREFIXES = ("Kuva ", "Tenet ", "Coda ")
_VARIANT_SUFFIXES = (" Prime", " Vandal", " Wraith", " Dex", " Umbra", " Prisma", " Carmine")


def _riven_core(name: str) -> str:
    """Reduce a weapon name to its riven-family core.

    Mirrors the site's getRivenFamilyName (MK1- strip + variant suffixes)
    plus the Kuva/Tenet/Coda prefix families. Variants share a riven, so
    a build for Kuva Sobek is the community reference for a Sobek riven.
    Deliberately does NOT strip Ak/Twin/Mutalist/Proboscis — those are
    separate riven families (e.g. Cernos vs Mutalist Cernos).
    """
    if name.startswith("MK1-"):
        name = name[4:]
    for prefix in _VARIANT_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
    for suffix in _VARIANT_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def get_trusted_build(weapon_name: str) -> dict | None:
    """Return the community trusted build for the weapon, if any.

    Prefers a build for the exact variant, then falls back to any build
    in the same riven family (e.g. Sobek → a Kuva Sobek build).
    """
    builds = get_trusted_builds(weapon_name)
    return builds[0] if builds else None


def _imported_builds() -> dict[str, list[dict]]:
    """Cached read of data/builds.db: weapon -> Ninjase builds, score desc.

    The db is written by src/overframe.py (manual import sweep) for
    weapons underframe has no community builds for. Reads are cached
    per file mtime so a re-import is picked up without a bot restart.
    """
    global _imported_cache
    try:
        mtime = BUILD_DB.stat().st_mtime
    except OSError:
        return {}
    if _imported_cache is not None and _imported_cache[0] == mtime:
        return _imported_cache[1]
    result = {}
    try:
        con = sqlite3.connect(BUILD_DB)
        rows = con.execute(
            "SELECT weapon, build_json FROM imported_builds"
            " ORDER BY score DESC").fetchall()
        con.close()
    except sqlite3.Error as e:
        logger.warning("builds.db unreadable: %s", e)
        return {}
    for weapon, raw in rows:
        try:
            result.setdefault(weapon, []).append(json.loads(raw))
        except json.JSONDecodeError:
            logger.warning("builds.db: bad row for %s", weapon)
    _imported_cache = (mtime, result)
    return result


def get_trusted_builds(weapon_name: str) -> list[dict]:
    """All trusted builds for the weapon or its riven family.

    Exact-variant builds first, then the rest of the riven family
    (e.g. Sobek → the Kuva Sobek builds), in bundle order. When the
    community has no builds, Ninjase imports from data/builds.db serve
    as the fallback (same ordering, by overframe score).
    """
    weapon_builds = [
        b
        for b in get_data().get("trusted_builds", [])
        if b.get("type") in BUILD_TYPES
    ]
    core = _riven_core(weapon_name)
    exact = [b for b in weapon_builds if b.get("itemName") == weapon_name]
    family = [
        b
        for b in weapon_builds
        if b.get("itemName") != weapon_name
        and _riven_core(b.get("itemName", "")) == core
    ]
    if exact or family:
        return exact + family
    imported = _imported_builds()
    exact = imported.get(weapon_name, [])
    family = [
        b
        for w, builds in imported.items()
        if w != weapon_name and _riven_core(w) == core
        for b in builds
    ]
    return exact + family


def get_heuristic_build(weapon_name: str) -> dict | None:
    """Generate a heuristic meta-template build from the weapon's stats."""
    data = get_data()
    weapon = next(
        (w for w in data.get("weapons", []) if w.get("name") == weapon_name), None
    )
    if weapon is None or weapon.get("type") not in BUILD_TYPES:
        return None

    mods = _generate_mods(weapon)
    if weapon["type"] == "Melee":
        # site Melee layout is [stance, exilus, main-0..main-7]
        mods = [None, None] + mods
    return {
        "itemName": weapon_name,
        "type": weapon["type"],
        "mods": mods,
        "arcanes": [],
        "customFireModes": [],
        "archon_shards": [],
        "activeConditionals": {},
        "externalStatuses": [],
        "customPolarities": [],
    }


def get_default_build(weapon_name: str) -> dict | None:
    """Return a default build for the weapon, or None if unsupported.

    Prefers the community trusted build for the weapon or its riven
    family; otherwise generates a heuristic meta-template from the
    weapon's base stats. Result uses the site's build format.
    """
    trusted = get_trusted_build(weapon_name)
    if trusted is not None:
        return trusted
    return get_heuristic_build(weapon_name)

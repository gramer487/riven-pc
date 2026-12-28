"""Riven DPS appraisal via underframe.site's simulation pipeline.

Converts an OCR'd riven into the site's stored-value format, fetches and
caches the site's script.js + wasm simulator, and runs the slot sweep in
a Node subprocess (src/sim_runner.js). Separate from underframe.py:
different lifecycle (binary assets, subprocess, OCR coupling vs. a cheap
cached dict lookup).
"""

import json
import logging
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote

import requests

import underframe

logger = logging.getLogger(__name__)

# --- constants ---------------------------------------------------------

ASSET_DIR = Path(__file__).parent.parent / "data" / "underframe_assets"
VERSION_FILE = ASSET_DIR / "version.json"
VERSION_TTL = 3600  # re-check the deploy version hourly
VERSION_URL = "https://www.underframe.site/api/version"
ASSET_URLS = {
    "script.js": "https://www.underframe.site/static/script.js",
    "dps_calculator.js": "https://www.underframe.site/static/dps_calculator.js",
    "dps_calculator.wasm": "https://www.underframe.site/static/dps_calculator.wasm",
}

SAMPLES = 20
SEED_BASE = 20260924  # fixed so the same riven grades identically every time
SIM_TIMEOUT = 120
SIM_RUNNER = Path(__file__).parent / "sim_runner.js"
LOCKED_MODS_FILE = Path(__file__).parent.parent / "data" / "locked_mods.json"


def _locked_mods(weapon: str | None = None) -> list[str]:
    """Locked mod names the slot sweep never offers as riven swap targets.

    A hand-edited JSON list; entries are either a bare mod name (locked
    everywhere) or {"mod": ..., "weapons": [...]} (locked only when the
    riven's weapon matches one of the names, case/underscore-insensitive).
    e.g. Acid Shells — its value is AoE on-kill damage the single-target
    sim can't see, so any swap looks free. Missing/corrupt file -> no locks.
    """
    try:
        with open(LOCKED_MODS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    if not isinstance(data, list):
        return []

    def norm(name) -> str:
        return str(name).replace("_", " ").lower().strip()

    target = norm(weapon)
    locked: list[str] = []
    for entry in data:
        if isinstance(entry, str):
            locked.append(entry)
        elif isinstance(entry, dict) and entry.get("mod"):
            weapons = entry.get("weapons")
            if isinstance(weapons, list):
                if any(norm(name) == target for name in weapons):
                    locked.append(str(entry["mod"]))
            else:
                locked.append(str(entry["mod"]))  # no weapons key = lock everywhere
    return locked

# OCR api_name -> site riven-stat name ("damage" is type-dependent, see
# _map_stat). Validated against the cached riven_stats tables at import.
STAT_NAME_MAP = {
    "damage": "BaseDamage",
    "multishot": "Multishot",
    "critical_chance": "Critical Chance",
    "critical_damage": "Critical Damage",
    "status_chance": "Status Chance",
    "status_duration": "Status Duration",
    "fire_rate_/_attack_speed": "Fire Rate/Attack Speed",
    "cold_damage": "ColdDamage",
    "electric_damage": "ElectricityDamage",
    "heat_damage": "HeatDamage",
    "toxin_damage": "ToxinDamage",
    "impact_damage": "ImpactDamage",
    "puncture_damage": "PunctureDamage",
    "slash_damage": "SlashDamage",
    "damage_vs_corpus": "Damage vs.Corpus",
    "damage_vs_grineer": "Damage vs.Grineer",
    "damage_vs_infested": "Damage vs.Infested",
    "corpus": "Damage vs.Corpus",
    "grineer": "Damage vs.Grineer",
    "infested": "Damage vs.Infested",
    "damagetocorpus": "Damage vs.Corpus",
    "damagetogrineer": "Damage vs.Grineer",
    "damagetoinfested": "Damage vs.Infested",
    "magazine_capacity": "Magazine Capacity",
    "reload_speed": "Reload Speed",
    "projectile_speed": "Projectile Speed",
    "punch_through": "Punch Through",
    "recoil": "Recoil",
    "weapon_recoil": "Recoil",
    "zoom": "Zoom",
    "range": "Range",
    "combo_duration": "Combo Duration",
    "initial_combo": "Initial Combo",
    "heavy_attack_efficiency": "Heavy Attack Efficiency",
    "heavy_attack_windup_speed": "Heavy Attack Windup Speed",
    "chance_to_gain_extra_combo_count": "AdditionalCombo CountChance",
    "finisher_damage": "FinisherDamage",
}

# Stats whose card values carry a unit (meters, seconds, flat count)
# instead of a percent — stored as-is, not divided by 100.
NON_PERCENT_STATS = {"punch_through", "range", "combo_duration", "initial_combo"}

# Stats printed as either "x1.32" (multiplier) or "+32%". Values in
# (1, 3) are multipliers -> fraction = v - 1; values >= 3 are percents.
FACTION_STATS = {
    "damage_vs_corpus", "damage_vs_grineer", "damage_vs_infested",
    "corpus", "grineer", "infested",
    "damagetocorpus", "damagetogrineer", "damagetoinfested",
}


class SimError(RuntimeError):
    """A failed simulation run, with the runner's failure stage."""

    def __init__(self, stage: str, detail: str):
        super().__init__(f"[{stage}] {detail}")
        self.stage = stage
        self.detail = detail


# --- riven conversion --------------------------------------------------

def _riven_type(weapon: str) -> str | None:
    """Mirror of the site's getRivenTypeForWeapon (script.js L368)."""
    data = underframe.get_data()
    w = next((x for x in data.get("weapons", []) if x.get("name") == weapon), None)
    if w is None:
        return None
    riven_type = w.get("type")
    if riven_type in ("Primary", "Secondary"):
        if w.get("subtype") == "Shotgun":
            return "Shotgun"
        if riven_type == "Secondary" or (riven_type == "Primary" and w.get("is_modular")):
            return "Pistol"
        return "Rifle"
    return riven_type


def _map_stat(api_name: str, riven_type: str) -> str | None:
    """OCR api_name -> site riven-stat name, or None if unknown."""
    if api_name in ("damage", "base_damage_/_melee_damage", "base_damage_%2F_melee_damage"):
        return "Melee Damage" if riven_type == "Melee" else "BaseDamage"
    return STAT_NAME_MAP.get(api_name)


def _stored_value(card_value, api_name: str, is_negative: bool, dispo: float, rank: int) -> float:
    """Convert a card value to the site's stored riven fraction.

    stored = signed_fraction / (disposition * (rank+1)/9)
      percent stat           : ±magnitude / 100
      non-percent stat       : ±magnitude           ("2.7m", "8.1s", flat)
      faction stat, v >= 3   : ±v / 100             (printed "+32%")
      faction stat, 1 < v < 3: ±(v - 1)             (printed "x1.32")
    """
    v = abs(float(card_value))
    if api_name in FACTION_STATS:
        fraction = v / 100.0 if v >= 3 else (v - 1.0 if v > 1 else 0.0)
    elif api_name in NON_PERCENT_STATS:
        fraction = v
    else:
        fraction = v / 100.0
    if is_negative:
        fraction = -fraction
    return round(fraction / (dispo * (rank + 1) / 9.0), 6)


def build_riven_mod(weapon: str, ocr_result: dict) -> tuple[dict | None, list[str]]:
    """Build the site-format riven entry from an OCR result.

    Returns (riven, warnings); riven is None when no stat survived
    conversion. Sign comes from the OCR bucket: positives are bonuses,
    the negative entry is a curse. This is correct for recoil too —
    ocr.py buckets a "+recoil" curse into `negative` and a "-recoil"
    bonus into `positives`, and the site stores recoil inverted, so the
    two inversions cancel.
    """
    data = underframe.get_data()
    # 2026-10-22 patch: every weapon's riven disposition is 1.2, and the site
    # dropped its per-weapon map (script.js getWeaponRivenDisposition returns
    # RIVEN_DEFAULT_DISPOSITION = 1.2 unconditionally). Mirror the constant.
    dispo = 1.2
    warnings: list[str] = []
    try:
        rank = ocr_result.get("mod_rank")
        rank = 8 if rank is None else int(rank)
    except (TypeError, ValueError):
        rank = 8
    rank = max(0, min(8, rank))

    riven_type = _riven_type(weapon)
    known = data.get("riven_stats", {}).get(riven_type or "", [])

    stats: list[dict] = []
    entries = [("pos", e) for e in ocr_result.get("positives") or []]
    neg = ocr_result.get("negative")
    if neg:
        entries.append(("neg", neg))

    for bucket, entry in entries:
        api_name = entry.get("api_name")
        if not api_name:
            warnings.append("A riven stat could not be identified and was skipped.")
            continue
        site_name = _map_stat(api_name, riven_type)
        if site_name is None:
            warnings.append(f'Unrecognized stat "{api_name}" was skipped.')
            continue
        if site_name not in known:
            warnings.append(f'"{site_name}" cannot roll on {riven_type or weapon} rivens — skipped.')
            continue
        value = entry.get("value")
        if value is None:
            warnings.append(f'"{site_name}" had no readable value and was skipped.')
            continue
        stats.append({
            "name": site_name,
            "value": _stored_value(value, api_name, bucket == "neg", dispo, rank),
        })

    if not stats:
        return None, warnings

    return {
        "isRiven": True,
        "name": f"{weapon} Riven Mod",
        "family": underframe._riven_core(weapon),
        "modType": "Riven",
        "disposition": dispo,
        "rank": rank,
        "stats": stats,
    }, warnings


# --- assets ------------------------------------------------------------

def ensure_assets(force: bool = False) -> None:
    """Download the site's script.js + wasm, keyed by the deploy version.

    Stale assets from the same deploy stay usable on fetch failure; a
    cold cache with no assets raises RuntimeError with a friendly note.
    On a version change the mod DB is refreshed too (same deploy).
    """
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    cached = {}
    if VERSION_FILE.exists():
        try:
            cached = json.loads(VERSION_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = {}

    assets_present = all((ASSET_DIR / name).exists() for name in ASSET_URLS)
    if (
        not force
        and cached
        and assets_present
        and time.time() - VERSION_FILE.stat().st_mtime < VERSION_TTL
    ):
        return  # fresh within TTL — no network needed

    try:
        version = requests.get(VERSION_URL, timeout=30).json().get("version")
    except Exception:
        version = None
    if version is None:
        if assets_present:
            logger.warning("Could not check underframe deploy version — using cached assets")
            return
        raise RuntimeError(
            "Could not reach underframe.site to download simulation assets — "
            "please try again in a moment."
        ) from None

    version_changed = cached.get("version") not in (None, version)
    if not force and not version_changed and assets_present:
        VERSION_FILE.write_text(
            json.dumps({"version": version, "fetched": time.time()}), encoding="utf-8"
        )
        return  # same deploy — just refresh the TTL stamp

    for name, url in ASSET_URLS.items():
        logger.info("Downloading %s ...", name)
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        tmp = ASSET_DIR / (name + ".tmp")
        tmp.write_bytes(resp.content)
        os.replace(tmp, ASSET_DIR / name)

    VERSION_FILE.write_text(
        json.dumps({"version": version, "fetched": time.time()}), encoding="utf-8"
    )

    if version_changed:
        underframe._data = None
        underframe.get_data(force_refresh=True)


# --- simulation --------------------------------------------------------

def run_sim(request: dict, timeout: int = SIM_TIMEOUT) -> dict:
    """Run the Node slot sweep on a request; raise SimError on failure."""
    try:
        proc = subprocess.run(
            ["node", str(SIM_RUNNER)],
            input=json.dumps(request),
            capture_output=True,
            timeout=timeout,
            text=True,
            encoding="utf-8",
        )
    except FileNotFoundError:
        raise SimError(
            "boot", "Node.js is not installed on this machine — cannot run the DPS simulation."
        ) from None
    except subprocess.TimeoutExpired:
        raise SimError("timeout", f"The simulation exceeded {timeout} seconds.") from None

    if proc.returncode != 0:
        try:
            err = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            err = {}
        if isinstance(err, dict) and err.get("stage"):
            raise SimError(err["stage"], err.get("error") or "Unknown simulation error")
        tail = (proc.stderr or "").strip()[-500:]
        raise SimError("boot", tail or f"Runner exited with code {proc.returncode}.")

    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise SimError("boot", "The simulation runner produced invalid output.") from None

    if not isinstance(result, dict) or not result.get("ok"):
        raise SimError(
            result.get("stage") if isinstance(result, dict) else "boot",
            result.get("error") if isinstance(result, dict) else "Invalid runner output",
        )
    return result


def _build_url(build: dict) -> str | None:
    """Link to the build's source page.

    Imported builds carry their overframe.gg page in `source_url`;
    otherwise underframe.site: featured_builds/<slug>. Falls back to
    slugifying the build name exactly like the site's slugifyBuildName
    (strip diacritics, keep only A-Za-z0-9, spaces/underscores become
    dashes). None when there is no name or slug to build a link from.
    """
    if build.get("imported"):
        return None  # screenshot-imported builds have no source page
    if build.get("source_url"):
        return build["source_url"]
    slug = build.get("slug")
    if not slug and build.get("name"):
        text = unicodedata.normalize("NFKD", str(build["name"]))
        text = "".join(c for c in text if not unicodedata.combining(c))
        text = re.sub(r"[^A-Za-z0-9\s_-]", "", text)
        text = re.sub(r"[\s_]+", "-", text)
        text = re.sub(r"-+", "-", text).strip("-")
        slug = text or None
    if not slug:
        return None
    return f"https://www.underframe.site/featured_builds/{quote(slug)}"


def appraise(weapon: str, ocr_result: dict, *, samples: int = SAMPLES,
             build: dict | None = None, fire_mode: str | None = None) -> dict:
    """Single entry point for the bot: OCR result -> slot-sweep verdicts.

    build=None runs the default build (trusted/family/heuristic);
    otherwise the given build is simulated. fire_mode names the weapon
    fire mode to sim ("Slam Attack", "Incarnon Form", ...); None lets
    the incarnon auto-override decide. Returns {"ok": True,
    build_title, build_url, build_source, riven_type, fire_mode,
    fire_modes, scenarios, warnings, missing_mods, timing_ms} or
    {"ok": False, reason, detail}.
    """
    if build is None:
        build = underframe.get_default_build(weapon)
    if build is None:
        return {
            "ok": False,
            "reason": "no_build",
            "detail": f"No default build is available for {weapon}.",
        }

    riven, warnings = build_riven_mod(weapon, ocr_result)
    if riven is None:
        return {
            "ok": False,
            "reason": "no_stats",
            "detail": "None of the riven's stats could be read.",
            "warnings": warnings,
        }

    if build.get("imported"):
        build_source = "imported"
        build_title = build["name"]
    elif build.get("name"):
        build_source = "family" if build.get("itemName") != weapon else "trusted"
        build_title = build["name"]
    else:
        build_source = "heuristic"
        build_title = f"{weapon} — generated build"
    build_url = _build_url(build)

    try:
        ensure_assets()
    except (RuntimeError, requests.RequestException) as exc:
        return {
            "ok": False,
            "reason": "sim_error",
            "detail": str(exc),
            "warnings": warnings,
        }

    request = {
        "apiDataPath": str(underframe.CACHE_FILE),
        "scriptPath": str(ASSET_DIR / "script.js"),
        "wasmJsPath": str(ASSET_DIR / "dps_calculator.js"),
        "wasmPath": str(ASSET_DIR / "dps_calculator.wasm"),
        "weapon": weapon,
        "samples": samples,
        "seedBase": SEED_BASE,
        "build": build,
        "buildTitle": build_title,
        "buildSource": build_source,
        "riven": riven,
        "lockedMods": _locked_mods(weapon),
    }
    # The site's fire-mode dropdown has no DOM headless, so the runner
    # always sims fire_modes[0] ("Normal Attack"). An explicit fire_mode
    # (from the bot's Fire Mode dropdown) wins; otherwise builds with the
    # incarnon active are meant to be read in Incarnon Form (that's the
    # number underframe.site shows for them) — sim that mode instead.
    # The runner falls back to its default if the weapon lacks the mode.
    if fire_mode:
        request["fireMode"] = fire_mode
    elif build.get("incarnon", {}).get("evolution_1_active"):
        request["fireMode"] = "Incarnon Form"
    try:
        result = run_sim(request)
    except SimError as exc:
        return {
            "ok": False,
            "reason": "sim_error",
            "detail": exc.detail,
            "warnings": warnings,
        }

    warnings += result.get("warnings") or []
    for scenario in result.get("scenarios") or []:
        cv = scenario.get("baseline", {}).get("cvPct")
        if cv is not None and cv < 0.5:
            warnings.append(
                f"The {scenario.get('label') or scenario.get('faction')} dummy dies almost "
                "instantly to this build (0% sample variance) — treat slot deltas there as rough."
            )
    py_type = _riven_type(weapon)
    if py_type and result.get("rivenType") and result["rivenType"] != py_type:
        warnings.append(
            f"Runner and Python disagree on the riven type "
            f"({result['rivenType']} vs {py_type})."
        )

    return {
        "ok": True,
        "build_title": build_title,
        "build_url": build_url,
        "build_weapon": build.get("itemName"),
        "build_source": build_source,
        "riven_type": result.get("rivenType"),
        "fire_mode": result.get("fireMode"),
        "fire_modes": result.get("fireModes") or [],
        "scenarios": result.get("scenarios") or [],
        "warnings": warnings,
        "missing_mods": result.get("missingMods") or [],
        "timing_ms": result.get("timingMs"),
    }


def _validate_stat_map() -> None:
    """Warn at import if any mapped name is absent from the stat tables."""
    if not underframe.CACHE_FILE.exists():
        return  # first boot — per-type validation at runtime instead
    try:
        with open(underframe.CACHE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        union = {n for table in data.get("riven_stats", {}).values() for n in table}
        for api_name, site_name in STAT_NAME_MAP.items():
            if site_name not in union:
                logger.warning(
                    "STAT_NAME_MAP %s -> %r not in the riven_stats tables",
                    api_name, site_name,
                )
    except Exception:
        logger.warning("Could not validate STAT_NAME_MAP against cached data", exc_info=True)


_validate_stat_map()

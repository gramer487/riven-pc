"""Overframe.gg Ninjase-build importer.

Overframe's public builds API has no working filters (every query param is
ignored) and its HTML pages sit behind a Cloudflare challenge. Two facts
make the import possible anyway:

1. The builds list is score-ordered and Ninjase's entire catalogue sits in
   the top few thousand rows — a bounded scan of the global list recovers
   all of his builds.
2. The mod/item catalogues are plain webpack chunks on static.overframe.gg
   (no Cloudflare), resolved through the runtime chunk map.

ONLY Ninjase (author id 2890) builds are imported — trust policy decided
by the user. Converted builds are cached in data/builds.db and
underframe.py reads them as a fallback when underframe.site has no
community builds for a weapon, so /appraise works for less popular
weapons.

This is a manual, re-runnable sweep:

    python src/overframe.py --import [--cap N] [--force]

The bot itself never touches this module — tls_client is imported lazily
inside _api() so the running bot does not need it installed.
"""

import argparse
import json
import logging
import re
import sqlite3
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("overframe")

DATA_DIR = Path(__file__).parent.parent / "data"
ASSET_DIR = DATA_DIR / "overframe_assets"
CATALOG_FILE = ASSET_DIR / "of_catalogs.json"
BUILD_DB = DATA_DIR / "builds.db"
CATALOG_TTL = 7 * 86400  # catalogues change rarely; hashes re-resolved after this

OF_BASE = "https://overframe.gg"
STATIC_BASE = "https://static.overframe.gg"
BUILDS_API = OF_BASE + "/api/v1/builds/"
NINJASE_ID = 2890

SCAN_PAGE = 500          # largest limit the API accepts
SCAN_CAP = 20000         # default scan depth (score-ordered offset); the
                         # tail beyond this is a few score-1 warframes
SCAN_EMPTY_STOP = 4      # stop after this many consecutive pages with no
                         # ninjase rows
API_RETRIES = 6
API_BACKOFF = 8.0
API_PAUSE = 1.5

BUILD_TYPES = {"Primary", "Secondary", "Melee", "Archgun"}
_TYPE_BY_CATEGORY = {"primary": "Primary", "secondary": "Secondary",
                     "melee": "Melee", "archgun": "Archgun"}
_POLARITY_BY_INT = {0: None, 1: "AP_ATTACK", 2: "AP_DEFENSE",
                    3: "AP_TACTIC", 4: "AP_POWER", 9: "AP_TACTIC"}  # 9 = stance slot

# Slot roles per weapon type (overframe slot_id -> position in the
# underframe mods array / "arcane"). Verified against live builds:
#   guns:     1-8 mains, 9 exilus, 10 arcane (10 slots)
#   melee:    1-8 mains, 9 stance — but the arcane/exilus positions SWAP
#             between weapons (10=arcane+11=exilus on glaives/talons/
#             zaws, 10=exilus+11=arcane on tonfas/daggers), and zaws add
#             a second arcane at 12. Melee slots 10+ are therefore
#             classified by mod path, not slot id (_melee_role).
_SLOT_ROLES = {
    "Primary": {**{i: i - 1 for i in range(1, 9)}, 9: 8, 10: "arcane"},
    "Secondary": {**{i: i - 1 for i in range(1, 9)}, 9: 8, 10: "arcane"},
    "Archgun": {**{i: i - 1 for i in range(1, 9)}, 9: 8, 10: "arcane"},
}


def _melee_role(slot_id: int, path: str):
    """Melee slot classification by mod path: slot 9 is the stance, any
    CosmeticEnhancers mod is an arcane (whichever slot it landed in),
    other mods in slots 10+ are the exilus, mains 1-8 map to positions 2-9."""
    if slot_id == 9:
        return 0  # stance
    if path.startswith("/Lotus/Upgrades/CosmeticEnhancers/"):
        return "arcane"
    if slot_id >= 10:
        return 1  # exilus
    return slot_id + 1  # main

_session = None


def _js_unescape(s: str) -> str:
    """Decode a JS single-quoted string (overframe's webpack JSON escaping)."""
    out = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            if s[i + 1] in ("'", '"', "\\", "/"):
                out.append(s[i + 1]); i += 2; continue
            if s[i + 1] in "ntr":
                out.append({"n": "\n", "t": "\t", "r": "\r"}[s[i + 1]]); i += 2; continue
            if s[i + 1] == "u":
                out.append(s[i:i + 6]); i += 6; continue
        out.append(s[i]); i += 1
    return "".join(out)


def _parse_db_chunk(text: str) -> dict:
    """Parse an overframe db chunk (e.exports=JSON.parse('...'))."""
    start = text.find("JSON.parse('")
    if start < 0:
        raise ValueError("chunk has no JSON.parse payload")
    body = text[start + len("JSON.parse('"):]
    return json.loads(_js_unescape(body[:body.find("')")]))


def _api():
    """Lazy tls_client session (Cloudflare JA3 gate — only the importer needs it)."""
    global _session
    if _session is None:
        import tls_client  # lazy: the bot never imports this
        _session = tls_client.Session(
            client_identifier="chrome_124", random_tls_extension_order=True)
        _session.headers.update({"Accept": "*/*",
                                 "Referer": "https://overframe.gg/"})
    return _session


def _get(url: str):
    """GET with retry/backoff — the API 403s intermittently under load."""
    for _ in range(API_RETRIES):
        resp = _api().get(url, timeout_seconds=25)
        if resp.status_code == 200:
            return resp
        time.sleep(API_BACKOFF)
    logger.warning("Failed after %d attempts: %s", API_RETRIES, url)
    return None


def _get_static(url: str) -> str:
    """Fetch from static.overframe.gg (no Cloudflare)."""
    resp = _api().get(url, timeout_seconds=60)
    if resp.status_code != 200:
        raise RuntimeError(f"{url} -> {resp.status_code}")
    return resp.text


def get_catalogs(force: bool = False) -> tuple[dict, dict]:
    """(items, mods) catalogues keyed by Lotus path, cached in
    data/overframe_assets/ for CATALOG_TTL. Chunk hashes are re-resolved
    from the webpack runtime each refresh."""
    if not force and CATALOG_FILE.exists():
        age = time.time() - CATALOG_FILE.stat().st_mtime
        if age < CATALOG_TTL:
            data = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
            return data["items"], data["mods"]

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    html = _get(OF_BASE + "/").text
    webpack = re.search(r"/_next/static/chunks/webpack-([a-f0-9]+)\.js", html)
    if not webpack:
        raise RuntimeError("webpack runtime chunk not found on homepage")
    runtime = _get_static(
        f"{STATIC_BASE}/_next/static/chunks/webpack-{webpack.group(1)}.js")

    def chunk_hash(name):
        # the runtime maps name->id and id->hash in two adjacent dicts:
        #   {461:"db/items",...} then {461:"1dba38bd...",...}
        id_m = re.search(rf'(\d+):"{name}"', runtime)
        if not id_m:
            raise RuntimeError(f"chunk {name} not in runtime map")
        # the hash-map keys are unquoted numeric literals ({461:"1dba..."}),
        # and only a hash value matches the 16-hex group
        h = re.search(rf'{id_m.group(1)}:"([a-f0-9]{{16}})"', runtime)
        if not h:
            raise RuntimeError(f"hash for {name} not resolvable")
        return h.group(1)

    items_raw = _get_static(
        f"{STATIC_BASE}/_next/static/chunks/db/items.{chunk_hash('db/items')}.js")
    mods_raw = _get_static(
        f"{STATIC_BASE}/_next/static/chunks/db/mods.{chunk_hash('db/mods')}.js")
    cats = {"items": _parse_db_chunk(items_raw), "mods": _parse_db_chunk(mods_raw)}
    CATALOG_FILE.write_text(json.dumps(cats, ensure_ascii=False), encoding="utf-8")
    return cats["items"], cats["mods"]


def _id_maps(items: dict, mods: dict) -> tuple[dict, dict]:
    """item id -> entry and mod id -> entry."""
    id2item = {v["id"]: v for v in items.values()
               if isinstance(v, dict) and "id" in v}
    id2mod = {v["id"]: v for v in mods.values()
              if isinstance(v, dict) and "id" in v}
    return id2item, id2mod


def scan_ninjase_builds(cap: int = SCAN_CAP) -> list[dict]:
    """All Ninjase builds found in the first `cap` rows of the score-ordered
    global list. Returns rows {id, title, score, item_id}."""
    rows = []
    empty = 0
    offset = 0
    while offset < cap:
        resp = _get(f"{BUILDS_API}?limit={SCAN_PAGE}&offset={offset}")
        if resp is None:
            break
        page = resp.json().get("results", [])
        if not page:
            break
        nin = [r for r in page
               if r.get("author", {}).get("username") == "ninjase"
               and r.get("author", {}).get("id") == NINJASE_ID]
        rows.extend({"id": r["id"], "title": r["title"], "score": r["score"],
                     "item_id": (r.get("item_data") or {}).get("id")}
                    for r in nin)
        empty = empty + 1 if not nin else 0
        if empty >= SCAN_EMPTY_STOP:
            break
        offset += SCAN_PAGE
        time.sleep(API_PAUSE)
    logger.info("Scan: %d ninjase builds in offsets 0..%d", len(rows), offset)
    return rows


def _underframe_mod_names(ud: dict) -> dict:
    return {m["Local Name"]: m for m in ud.get("mods", [])}


def _incarnon_active(title: str) -> bool:
    """Title heuristic (user decision): 'INCARNON' in the title -> Incarnon
    Form. 'IncarnOFF'-only titles (ninjase's normal-form variants) stay off."""
    t = title.lower()
    if "incarn" not in t:
        return False
    return not ("incarnoff" in t and "incarnon" not in t)


def convert_build(build: dict, id2item: dict, id2mod: dict, ud: dict):
    """Convert an overframe build JSON to an underframe-site build dict.

    Returns (converted, warnings) or (None, warnings) when the build is
    for a non-weapon item or nothing survives conversion.
    """
    warnings = []
    item = id2item.get(build.get("item"))
    if item is None or not isinstance(item, dict):
        return None, [f"item {build.get('item')} unknown in items catalog"]
    categories = item.get("categories") or []
    if "weapon" not in categories:
        return None, [f"'{item.get('name')}' is not a weapon ({categories})"]
    weapon_name = item.get("name")
    btype = next((t for c, t in _TYPE_BY_CATEGORY.items() if c in categories), None)
    if btype is None:
        # sentinel weapons ('weapon/sentinel-weapon') take their type from
        # the underframe weapon list — they sim like a regular gun
        ud_weapon = next(
            (w for w in ud.get("weapons", []) if w.get("name") == weapon_name), None)
        if ud_weapon is not None and ud_weapon.get("type") in BUILD_TYPES:
            btype = ud_weapon["type"]
    if btype not in BUILD_TYPES:
        return None, [f"'{weapon_name}' unsupported type ({categories})"]

    ud_mods = _underframe_mod_names(ud)
    ud_arcanes = {a.get("arcane_name") for a in ud.get("arcanes", [])}

    slots = [s for s in build.get("slots", []) if isinstance(s, dict)]
    size = 10 if btype == "Melee" else 9
    mods = [None] * size
    arcanes = []
    custom_pols = ["AP_UNIVERSAL"] * size
    has_exilus = False
    for slot in slots:
        sid = slot.get("slot_id")
        mod_id = slot.get("mod")
        if not isinstance(mod_id, int):
            continue  # empty slot
        of_mod = id2mod.get(mod_id)
        if not isinstance(of_mod, dict):
            warnings.append(f"{weapon_name}: unknown mod id {mod_id}")
            continue
        path = of_mod.get("path", "")
        if btype == "Melee":
            role = _melee_role(sid, path)
        else:
            role = _SLOT_ROLES[btype].get(sid)
        if role is None:
            continue
        pol = _POLARITY_BY_INT.get(slot.get("polarity"), "AP_UNIVERSAL")
        if role == "arcane":
            if path.startswith("/Lotus/Upgrades/CosmeticEnhancers/"):
                name = of_mod.get("name")
                if name in ud_arcanes:
                    arcanes.append(name)
                else:
                    warnings.append(f"{weapon_name}: arcane '{name}' not on underframe")
            else:
                warnings.append(f"{weapon_name}: slot {sid} unexpected non-arcane mod")
            continue
        if of_mod.get("name") == "Riven Mod" or "/RivenMods/" in path:
            continue  # riven slot — the sweep fills it with the user's riven
        ud_mod = ud_mods.get(of_mod.get("name"))
        if ud_mod is None:
            warnings.append(f"{weapon_name}: mod '{of_mod.get('name')}' not on underframe")
            continue
        rank = slot.get("rank")
        if rank is None:
            rank = int(ud_mod.get("Fusion Limit") or 0)
        mods[role] = {"name": of_mod["name"], "rank": rank}
        custom_pols[role] = pol
        if btype != "Melee" and role == 8:
            has_exilus = True
        if btype == "Melee" and role == 1:
            has_exilus = True

    if not any(mods):
        return None, warnings + [f"{weapon_name}: no usable mods"]

    converted = {
        "itemName": weapon_name,
        "type": btype,
        "name": build.get("title") or weapon_name,
        # the API's own url field is the canonical build page; /builds/{id}/
        # 307-redirects to a generic item page, so never synthesize that
        "source_url": OF_BASE + (build.get("url")
                                 or f"/build/{build.get('id')}/"),
        "score": build.get("score") or 0,
        "mods": mods,
        "arcanes": arcanes,
        "customPolarities": custom_pols,
        "customFireModes": [],
        "archon_shards": [],
        "companionWeaponMods": [],
        "externalAbilities": [],
        "externalBuffs": [],
        "externalStatuses": [],
        "externalWeaponBuffs": [],
        "helminth": {},
        "partnerBuilds": [],
        "progenitor": {},
        "tags": [],
        "activeConditionals": {},
        "incarnon": {
            "evolution_1_active": _incarnon_active(build.get("title") or ""),
            "evolution_2_perk": None,
            "evolution_3_perk": None,
            "evolution_4_perk": None,
            "evolution_5_perk": None,
        },
        "potatoEnabled": True,
        "exilusEnabled": has_exilus,
        "arcaneEnabled": bool(arcanes),
    }
    return converted, warnings


def open_build_db():
    """Open data/builds.db with the schema ensured."""
    con = sqlite3.connect(BUILD_DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS imported_builds ("
        " build_id INTEGER PRIMARY KEY,"
        " weapon TEXT NOT NULL,"
        " name TEXT NOT NULL,"
        " build_json TEXT NOT NULL,"
        " source_url TEXT,"
        " score INTEGER,"
        " imported_at TEXT)"
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_weapon ON imported_builds(weapon)")
    return con


def write_imports(weapon: str, converted: list):
    """Replace the cached builds for one weapon with the new conversion."""
    con = open_build_db()
    con.execute("DELETE FROM imported_builds WHERE weapon = ?", (weapon,))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    for b in converted:
        con.execute(
            "INSERT INTO imported_builds"
            " (build_id, weapon, name, build_json, source_url, score, imported_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (b["of_id"], weapon, b["name"],
             json.dumps({k: v for k, v in b.items() if k != "of_id"},
                        ensure_ascii=False),
             b["source_url"], b.get("score", 0), stamp),
        )
    con.commit()
    con.close()


def _uncovered_weapons(ud: dict) -> list[str]:
    """Underframe weapons whose riven family has NO community builds."""
    from underframe import get_trusted_builds  # flat import, run from src/
    names = []
    for w in ud.get("weapons", []):
        if w.get("type") not in BUILD_TYPES:
            continue
        if not get_trusted_builds(w.get("name")):
            names.append(w["name"])
    return names


def import_missing(cap: int = SCAN_CAP, force: bool = False):
    """The sweep: import Ninjase builds for every uncovered weapon."""
    from underframe import get_data, get_trusted_builds  # flat import, run from src/
    ud = get_data()
    items, mods = get_catalogs(force=force)
    id2item, id2mod = _id_maps(items, mods)

    uncovered = _uncovered_weapons(ud)
    logger.info("Uncovered weapons: %d", len(uncovered))

    of_name_by_item = {iid: e.get("name") for iid, e in id2item.items()
                       if isinstance(e, dict)}
    uncovered_lower = {n.lower(): n for n in uncovered}

    nin_rows = scan_ninjase_builds(cap=cap)
    weapon_rows = [r for r in nin_rows
                   if (of_name_by_item.get(r["item_id"]) or "").lower() in uncovered_lower]
    logger.info("Ninjase rows for uncovered weapons: %d", len(weapon_rows))

    by_weapon = {}
    for r in sorted(weapon_rows, key=lambda r: (-(r["score"] or 0), r["id"])):
        name = of_name_by_item[r["item_id"]]
        by_weapon.setdefault(uncovered_lower[name.lower()], []).append(r)

    imported = {}
    all_warnings = []
    for weapon, rows in by_weapon.items():
        converted = []
        for r in rows:
            resp = _get(f"{BUILDS_API}{r['id']}/")
            if resp is None:
                all_warnings.append(f"{weapon}: failed to fetch build {r['id']}")
                continue
            conv, warns = convert_build(resp.json(), id2item, id2mod, ud)
            if conv is None:
                all_warnings.extend(warns)
                continue
            conv["of_id"] = r["id"]
            converted.append(conv)
            all_warnings.extend(warns)
            time.sleep(API_PAUSE)
        if converted:
            write_imports(weapon, converted)
            imported[weapon] = converted
            logger.info("%s: %d build(s) imported", weapon, len(converted))

    print("\n=== Import summary ===")
    print(f"underframe weapons without community builds: {len(uncovered)}")
    print(f"weapons with a Ninjase build on overframe:    {len(imported)}")
    print(f"builds imported:                              {sum(len(v) for v in imported.values())}")
    print(f"still uncovered:                              {len(uncovered) - len(imported)}")
    if all_warnings:
        print(f"\nwarnings ({len(all_warnings)}):")
        for w in all_warnings[:60]:
            print("  -", w)
        if len(all_warnings) > 60:
            print(f"  ... and {len(all_warnings) - 60} more")
    still = [n for n in uncovered if not get_trusted_builds(n)]
    if still:
        print("\nstill uncovered:")
        for n in sorted(still):
            print("  ", n)
    return imported


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--import", dest="do_import", action="store_true",
                    help="run the import sweep")
    ap.add_argument("--cap", type=int, default=SCAN_CAP,
                    help=f"scan depth (score-ordered offset, default {SCAN_CAP})")
    ap.add_argument("--force", action="store_true",
                    help="re-download the item/mod catalogues")
    args = ap.parse_args()
    if args.do_import:
        import_missing(cap=args.cap, force=args.force)
    else:
        ap.print_help()

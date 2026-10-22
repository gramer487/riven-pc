"""Assemble a site-format underframe build from a build-screenshot OCR result.

buildocr.read_build() returns the cards it read in reading order; the site's
build object instead wants them in its fixed slot layout, with stances and
exilus mods in their own slots. The catalogue decides which is which.
"""

from __future__ import annotations

import underframe


def build_from_ocr(weapon: str, build_ocr: dict) -> dict | None:
    """Return a site-format build for `weapon`, or None if the sim can't take it.

    Ranks the OCR could not read (None) become 0 — the site's own pipeline
    treats a missing rank as rank 0.
    """
    data = underframe.get_data()
    entry = next((w for w in data.get("weapons", []) if w.get("name") == weapon), None)
    if entry is None or entry.get("type") not in underframe.BUILD_TYPES:
        return None
    wtype = entry["type"]

    mod_types = {m.get("Local Name"): m.get("Type") for m in data.get("mods", [])}
    exilus_names = set(data.get("exilusMods") or [])

    stance = exilus = None
    mains: list[dict] = []
    for detected in build_ocr.get("mods") or []:
        name = detected.get("name")
        if not name:
            continue
        mod = {"name": name, "rank": detected.get("rank") or 0}
        if wtype == "Melee" and stance is None and mod_types.get(name) == "STANCE":
            stance = mod
        elif wtype != "Archgun" and exilus is None and name in exilus_names:
            exilus = mod
        else:
            mains.append(mod)

    if wtype == "Melee":
        # Site layout: [stance, exilus, main-0..main-7]. With an empty exilus
        # slot the array is one shorter and the mains shift up; exilusEnabled
        # False below tells the site to read it that way.
        mods = ([stance, exilus] if exilus else [stance]) + mains[:8]
    else:
        # Gun layout: [main-0..main-7, exilus]. Pad the mains so the exilus
        # keeps index 8 even when the screenshot only showed some of them.
        # Archguns have no exilus slot.
        mods = (mains + [None] * max(0, 8 - len(mains)))[:8]
        if exilus:
            mods.append(exilus)

    return {
        "itemName": weapon,
        "type": wtype,
        "name": f"{weapon} — imported build",
        "imported": True,
        "exilusEnabled": exilus is not None,
        "mods": mods,
        "arcanes": [a["name"] for a in build_ocr.get("arcanes") or [] if a.get("name")],
        "customFireModes": [],
        "archon_shards": [],
        "activeConditionals": {},
        "externalStatuses": [],
        "customPolarities": [],
    }

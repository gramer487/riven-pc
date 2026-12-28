# Architecture

System design and data flow for the Riven Appraisal Bot.

> **Branch note:** this document describes the `appraisal` branch. The old pricing system (XGBoost model, trash floor, WFM cross-ref) is retired here but unchanged on `main` — its algorithm docs live in [logic.md](logic.md).

## Overview

```
                    ┌──────────────────┐
                    │   Discord / Bot   │
                    └────────┬─────────┘
                             │ screenshot / image URL
              ┌──────────────┼──────────────┐
              │              │              │
     ┌────────▼─────────┐    │    ┌────────▼─────────┐
     │     ocr.py       │    │    │   grading.py     │
     │  + ocr_engine.py │    │    │ GradeCalculator  │
     │  (OCR pipeline)  │    │    └────────┬─────────┘
     └────────┬─────────┘    │             │ grade letters
              │              │             │
              │ weapon, stats, rolls, MR   │
              │              │             │
     ┌────────▼──────────────▼─────────────▼─────────┐
     │                bot.py                         │
     │  /appraise · /bis · /devbis · /stats          │
     └──┬────────────────────────────┬───────────────┘
        │ grades embed (immediately) │ sim embed (edit_original_response)
        │                            │
        │              ┌─────────────▼─────────────┐
        │              │      underframe.py        │
        │              │  /api/data bundle cache   │
        │              │  trusted/family builds    │
        │              │  └── data/builds.db       │
        │              │      (Ninjase fallback)   │
        │              └─────────────┬─────────────┘
        │                            │ build JSON
        │              ┌─────────────▼─────────────┐
        │              │     underframe_sim.py     │
        │              │  riven conversion, assets │
        │              │  Node subprocess driver   │
        │              └─────────────┬─────────────┘
        │                            │ JSON on stdin/stdout
        │              ┌─────────────▼─────────────┐
        │              │      sim_runner.js        │
        │              │  site's script.js behind  │
        │              │  DOM shim + wasm combat   │
        │              └───────────────────────────┘
        │
        ▼
```

## Component Map

### Runtime

| Module | Role | Dependencies |
|---|---|---|
| `bot.py` | Discord bot: command definitions, owner gate, executors, embeds, build dropdown | discord.py, ocr, grading, underframe, underframe_sim |
| `ocr.py` | Screenshot OCR parsing: preprocess → engine → stats/rolls/MR extraction | PIL, cv2, numpy, ocr_engine |
| `ocr_engine.py` | Unified OCR engine init — PaddleOCR v5 → RapidOCR → EasyOCR fallback, normalized output | PIL, rapidocr/easyocr |
| `grading.py` | Stat value → grade letter (dispo-aware, rank-normalized) | stdlib + data files |
| `wfm_auction.py` | warframe.market auction link → OCR-shaped riven result (entry API, WFM→canonical stat slug aliases) | `requests`, `trash_detector` |
| `underframe.py` | underframe.site `/api/data` bundle cache; community build lookup (trusted + riven-family, `data/builds.db` Ninjase fallback) | `requests` |
| `underframe_sim.py` | DPS sim driver: asset cache (script.js/wasm), riven → site-fraction conversion, Node subprocess, single `appraise()` entry point | `requests`, Node (subprocess) |
| `sim_runner.js` | Node runner — executes the site's own stat pipeline + wasm combat sim headlessly | Node ≥ 18 |

### Legacy pricing modules (on disk, not wired into the bot — full on `main`)

`inference.py`, `price_checker.py`, `model_formula.py`, `model_export.py`, `features.py`, `pricing.py`, `trash_cache.py`, `train.py`, `prepare_training_data.py`, `build_market_stats.py`, `dispo_fetcher.py`.

## Data Flow

### `/appraise` flow

```
User: /appraise <attachment> [url]
                    │
                    │ defer(ephemeral, thinking)
    ┌───────────────▼─────────────────────┐
    │  attachment bytes / image URL       │
    │  → process_riven_image() in         │
    │  _executor (max_workers=2)          │
    │  → {weapon, positives[], negative,  │
    │     rolls, mr, mod_rank, review…}   │
    │  WFM auction link → fetch_auction_  │
    │  riven() instead — same dict shape  │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  Trash gate: stat_weights scoring   │
    │  (any bonus ≤2 / curse ≥9 → trash)  │
    │  → "worth base value" note + WFM    │
    │    cheapest online price, reveal/   │
    │    back buttons, no grades or sim   │
    └───────────────┬─────────────────────┘
                    │ not trash
    ┌───────────────▼─────────────────────┐
    │  Grades embed sent immediately      │
    │  (GradeCalculator, rank = mod_rank  │
    │  or 8) — user waits on the sim      │
    └───────────────┬─────────────────────┘
                    │ (parallel)
    ┌───────────────▼─────────────────────┐
    │  _sim_executor (max_workers=2):     │
    │  _appraise_setup(weapon, ocr)       │
    │  • underframe.get_trusted_builds()  │
    │    exact itemName, then riven-core  │
    │    family; capped at 25             │
    │  • appraise(weapon, ocr, build=    │
    │    builds[0]) → Node sim            │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  edit_original_response:            │
    │  final embed (build title — linked  │
    │  to its underframe.site page,       │
    │  grades, best-slot fields)          │
    │  + BuildSelectView when ≥2 builds   │
    │    or ≥2 fire modes                 │
    │  • dropdowns re-run the sim for the │
    │    picked build / fire mode, edit   │
    │    the message in place             │
    └─────────────────────────────────────┘
```

### Simulation flow (inside `underframe_sim.appraise`)

```
appraise(weapon, ocr_result, build)
  │
  ├─ build_riven_mod(): OCR entries → site-format riven
  │    stored = signed_fraction / (disposition × (rank+1)/9)
  │    percent stats ÷100, faction x1.32 → v−1,
  │    disposition is the patched constant 1.2 (2026-10-22 flatten)
  │
  ├─ scenarios: default Grineer dummy, + one per distinct faction
  │    named by the riven's faction stats or the build's faction
  │    mods (site preset scaled to SP lvl 145); a Grineer-only
  │    source also gets a Corpus preset (non-matching dummy)
  │
  ├─ request["fireMode"] = "Incarnon Form" when the build's
  │    incarnon evolution_1_active
  │
  └─ run_sim(request) → node sim_runner.js (stdin/stdout JSON)
       │
       ├─ load site's script.js via vm.runInThisContext
       │    behind a DOM shim; populate AppState from
       │    data/underframe_data.json
       │
       ├─ cache_app_state(static token) — the blank static
       │    app-state is uploaded once, every variant then
       │    sends only its conditionalStats (~4× faster)
       │
       ├─ per variant (baseline + one per main slot, ×2
       │    conditional passes):
       │    • AppState.activeConditionals / externalStatuses /
       │      externalBuffs synced from the build
       │    • getStatsForBuild → weaponStats
       │    • getConditionalStats → conditionalStats
       │    • fire mode (req.fireMode override or fire_modes[0])
       │    • wasm input: maxTime 5s, stance combo (Melee),
       │      initialCombo capped at 220, useAccurateAmmo
       │    • Module.seed_rng(seedBase + i) — SAME seeds for
       │      every variant (paired sampling), 20 samples
       │
       └─ response: scenarios[] with baseline {dps, sd, cvPct,
          samples, modeName}, slots[], best (only if delta > 0),
          noConditionals pass, missingMods, warnings
```

### Context menu ("Price Check Riven") flow

Right-click image → OCR (same executor) → OCR readout embed (`_build_ocr_embed`).

## Key Design Decisions

### 1. Run the site's own pipeline — no reimplementation

**Why**: Warframe math is enormous (46K+ lines of stat logic: incarnons, conditionals, combo, arcanes, weapon quirks). Any Python reimplementation would drift from the numbers players actually compare against on underframe.site.

**How**: `sim_runner.js` downloads the site's `script.js` and `dps_calculator.wasm`, strips the line-1 `import`, evaluates it in Node behind a minimal DOM shim, and calls the site's own `getStatsForBuild`, `getConditionalStats`, and `calculate_dps_wasm`. Verified byte-identical to the site for reference builds.

### 2. Deterministic paired sampling

20 Monte-Carlo samples per variant, `seed_rng(seedBase + i)` with the same seed set for every variant — baseline and slot variants share seeds, so deltas are paired-sample differences, not independent noise. A fixed `seedBase` makes the same riven grade identically across runs, processes, and users.

### 3. Static app-state caching

The wasm input carries a large static `appState` (weapon/mod/stance tables). The runner uploads the blank static state once (`cache_app_state` token) and every variant sends only its conditionalStats + the token reference — ~9.4KB instead of ~60KB per call, ~4× faster.

### 4. Two conditional passes per scenario, one verdict shown

Community builds store `activeConditionals` at max stacks. "Off" must be explicit — `getStatsForBuild` auto-activates any build conditional missing from `activeConditionals` — so the runner forces `{isActive: false, stacks: 0, auto: false}` for every conditional (the `auto: false` also stops incarnon defaults from reasserting). Each scenario reports both passes; the embed shows the conditionals one and a **Show non conditional verdict** button swaps every field to the other pass.

### 5. Incarnon builds sim Incarnon Form

The site's fire-mode dropdown has no DOM headlessly — `getCurrentSelectedFireModeName` always returns `fire_modes[0]`. The bot sends `fireMode: "Incarnon Form"` when the build's `incarnon.evolution_1_active` is true (that's the number underframe.site displays); the runner overrides the mode, labels it in the embed, and falls back with a warning if the weapon lacks the mode. **Fire-mode dropdown (2026-10-01):** the runner now returns the weapon's available modes (`fireModes` from `weaponStats[].mode_name`) and the mode actually simmed; the bot offers a Fire Mode select whenever there are ≥2, and an explicit pick wins over the incarnon default — no per-weapon hardcoded exceptions (Magistar: Normal Attack 35.8k → Slam Attack 216.1k). The stance-combo selection moved into `runVariant` so it follows the actual mode — Slam Attack pairs with the stance's Slam combo instead of the Normal Attack combo list.

### 6. External buffs are synced, not dropped

Builds carry `externalBuffs` (External Serration, Nourish) and `externalStatuses` (primed statuses Condition Overload counts). The site reads these from `AppState`, not the build object — the runner mirrors the site's build-load sync so they aren't silently dropped.

### 7. Community builds only — Ninjase fallback for uncovered weapons

The generated/heuristic fallback build was removed (2026-09-28): verdicts are only ever against underframe.site community builds. The default build is the first trusted build in bundle order; the dropdown (≤25 builds) covers the rest. **Imported fallback (2026-10-05):** when the community has no builds for a weapon (the failure mode for less popular weapons), `get_trusted_builds` falls back to cached builds in `data/builds.db` — imports of **Ninjase's** (overframe author id 2890) builds, the only creator trusted for import (user decision). `src/overframe.py` is the manual, re-runnable importer: it resolves overframe's webpack item/mod catalogues (static.overframe.gg chunks — no Cloudflare), scans the score-ordered global builds list (all of Ninjase's catalogue sits in the top ~5.5K rows; scan cap 20K), converts his builds for underframe-uncovered weapons to the site's build dict (slot layouts verified live: guns 1-8 mains/9 exilus/10 arcane; melee 1-8 mains/9 stance, but the arcane/exilus positions **swap between weapons** — 10=arcane+11=exilus on glaives/talons/zaws, 10=exilus+11=arcane on tonfas/daggers, zaws add a second arcane at 12 — so melee slots 10+ are classified by mod path: CosmeticEnhancers → arcane), and writes `data/builds.db` (`imported_builds` keyed by build id). Community builds always win when present; the fallback uses the same exact-first-then-riven-family ordering, then overframe score. Incarnon-form default comes from a title heuristic ("INCARNON" in the title → Incarnon Form; "IncarnOFF" titles stay off) — users can switch modes via the dropdown. Imported builds link to their overframe.gg page (`source_url`) instead of a bogus underframe slug. Riven slots in imported builds are dropped — the sweep fills them with the user's riven. The bot never imports overframe itself (`tls_client` imported lazily inside the importer). Re-run `python src/overframe.py --import` after deleting `data/builds.db` to refresh the catalogue.

### 8. Riven conversion to site fractions

The site stores riven stats as `signed_fraction / (disposition × (rank+1)/9)` — not card values. Conversion: percent stats ÷100, non-percent as-is, faction stats x1.32 → v−1 (or ÷100 when ≥3). **Flattened dispositions (2026-10-22 patch):** every weapon's riven disposition is now 1.2 — DE flattened the whole table, and underframe.site hardcodes the same value (`RIVEN_DEFAULT_DISPOSITION` in its script.js) and no longer ships a per-weapon map. The bot mirrors the constant in both the sim and grading (`DISPOSITIONS_FLATTENED` / `RIVEN_DISPOSITION` in grading.py); per-weapon sources (dispo.json, the public export overlay) are ignored until dispositions diverge again.

### 9. Faction bonuses get per-faction scenarios

`Damage vs. Corpus` contributes zero vs the Grineer dummy — the same is true for a Bane/Cleanse/Expel/Smite mod. Scenarios cover every faction named by a `Damage vs.` riven stat **or** by a build faction mod (detected via the catalogue's `GAMEPLAY_FACTION_DAMAGE` stat), each on the site's own preset scaled to SP level 145. The default Grineer dummy covers Grineer; when Grineer is the only source, a Corpus preset is added as the non-matching dummy — the field names the scenario.

### 10. Trash gate before grades

Worthless rolls never reach the grades/sim path. Any bonus with `positive_weight <= 2`, a curse with `negative_weight >= 9`, or a parse with no negative stat at all (every riven has exactly one — a missing one means OCR dropped a line) flags the riven trash: the bot replies with a "worth base value" note plus the cheapest **online** warframe.market listing for that weapon's riven (offline sellers are usually the cheapest, so the status filter is load-bearing; stats without a `negative_weight` can't roll negative and skip the curse check). A 2-positive (2p1n) riven is trash unless the roll guide (`data/Rolls & Resources - Rolls(1).csv`) blesses the exact combo — a `NONE` in one of the weapon's positive tiers (e.g. `CC | CD | NONE`) — matched by weapon family, like the exceptions file. Each reason line names the fix, in the guide's own abbreviations: a worthless bonus points at the guide's first best stat the riven lacks (`+Ammo Maximum <- suggested stat: TOX`), a bad curse at the guide's best negative (`<- suggested negative: Z`), and the 2p1n line at `could be 3p1n`. One button runs the full appraisal anyway; the revealed embed carries a button back to the verdict. `data/trash_exceptions.json` exempts stats per weapon — the OCR'd weapon's `positives`/`negatives` lists shield only those stats (Laetum/Phenmor/Felarx/Verglas −Critical Chance, which thrive on non-crits); weapon matching is case/space/underscore/hyphen-insensitive and by family (a "Sobek" entry covers "Kuva Sobek" — the sheet's recommendations span the whole variant family), stat keys accept any spelling.

### 11. Dev mode gate

`/appraise` takes an optional `dev` password compared against `DEVPASS` in `.env` — wrong password gets "Permission denied." and nothing else runs. Non-dev output is user-clean: trash reasons name the triggering stat only (no weights), and the embed's warnings field is dropped entirely (sim warnings + OCR-confidence note). Dev mode restores both. The dev flag threads through `TrashNoteView` / `BackToTrashButton` / `BuildSelectView`, so reveal, dropdown re-sims, and back-to-verdict all honor the same mode.

## Data Files

| File | Role | Freshness |
|---|---|---|
| `data/locked_mods.json` | Mods never offered as riven swap targets — bare name = all weapons, `{"mod", "weapons"}` = only those weapons | Manual |
| `data/trash_exceptions.json` | Trash-gate exemptions per weapon — listed stats never flag (e.g. −Critical Chance on Laetum); matched by weapon family | Manual |
| `data/underframe_data.json` | underframe.site `/api/data` bundle — weapons, mods, trusted builds, riven stats | 24h TTL (gitignored) |
| `data/underframe_assets/` | `script.js`, `dps_calculator.js`, `dps_calculator.wasm`, version stamp; also the importer's `of_catalogs.json` (overframe item/mod catalogue cache, 7d TTL) | 1h version re-check, stale-assets fallback (gitignored) |
| `data/builds.db` | Imported Ninjase builds per uncovered weapon (`imported_builds` — build_json, source_url, score) | Committed — no TTL, refreshed by the manual sweep `python src/overframe.py --import` |
| `data/bis.json` | Community best-in-slot rolls per weapon (best combo, negative, replacement, note) — `/bis` | Gitignored — lives on the server, edited live by `/devbis` |
| `data/dispo.json` | Weapon dispositions — ignored while `DISPOSITIONS_FLATTENED` (all 1.2, 2026-10-22 patch) | Manual update |
| `data/stats.json` | Persisted `/stats` counters — rivens appraised + salted user-ID HMACs (salt in `stats_salt.txt` beside it) | Runtime (gitignored) |
| `data/weapons.json` | Weapon catalogue (types, incarnon flags) | Manual update |
| `data/stat_aliases.json` | Stat abbreviation → API name | Static |
| `data/stat_weights.json` | Per-stat weights — grading + trash gate (bonus ≤2 / curse ≥9 → trash) | Static |
| `data/Rolls & Resources - Rolls(1).csv` | Community best-stat guide per weapon (Google Sheet CSV export fetched every 5 min; this file is the offline fallback) | Live (5 min TTL) |
| `.env` | `DISCORD_TOKEN`, `OWNERUID`, `DEVPASS` (dev-mode password), `BUILDERUID` (/devbis) | Manual (gitignored, never commit) |

## External Dependencies

| Service | Purpose | Notes |
|---|---|---|
| underframe.site `/api/data` + `/api/version` | Build/mod database + sim assets | Cold-cache first run downloads ~6MB |
| Discord API | Bot gateway | Standard bot limits |
| RapidOCR / PaddleOCR / EasyOCR | Local OCR engines (fallback chain) | N/A (local) |

## Discord Bot Commands

| Command | Type | Description |
|---|---|---|
| `/appraise <image\|url> [invisible] [dev]` | Slash | OCR (or warframe.market auction link via the entry API) → trash gate → grades → DPS slot sweep vs underframe.site community builds; `dev` = password vs `.env` `DEVPASS` — wrong password → "Permission denied.", non-dev hides stat weights + sim warnings |
| `/bis <weapon> [invisible]` | Slash | Best-in-slot roll from `data/bis.json`, matched by weapon family (weapon autocompletes with the weapons that have a filled entry); temporarily guild-scoped to `BIS_GUILD_ID` until bis.json is filled |
| `/devbis <create\|update> <weapon> <first> <negative> <replacement> [note] [second]` | Slash | Builder-only (`BUILDERUID`) — writes `data/bis.json` entries directly (weapon autocomplete depends on the action: create = no entry yet, update = already filled); guild-scoped to `BIS_GUILD_ID`, admin-only there |
| `/stats [invisible]` | Slash | Owner-only usage stats — unique users + rivens appraised; persisted in `data/stats.json` (user IDs as salted HMACs only) |
| `Price Check Riven` | Context menu | Right-click riven screenshot → OCR readout embed |

All commands default `invisible=True` (ephemeral). All commands are open to everyone; `/stats` is owner-only (`OWNERUID` from `.env`).

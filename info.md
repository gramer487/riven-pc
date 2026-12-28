# Project Info — Riven Appraisal Bot

> **Purpose:** This file provides everything another agent (or developer) needs to understand this project, make changes, and avoid breaking things. Read this before touching any code.

---

## 1. What This Project Is

A Discord bot that **grades Warframe riven mods from screenshots** and — for `/appraise` — **finds the best mod slot to swap the riven into, via DPS simulation**. The simulation runs **underframe.site's own JavaScript stat pipeline and WebAssembly combat engine** headlessly in a Node subprocess, so verdicts match the numbers the community sees on underframe.site.

**One interface:** a Discord bot — `/appraise`, `/bis`, `/devbis`, `/stats`, plus a right-click context menu for OCR.

**History:** the project used to be an ML riven **price checker** (XGBoost, 1,544 trees, trained on ~76K listings). Riven pricing collapsed after the 2026-09-24 market crash (Iceblade update), and the bot pivoted to appraisal. The pricing modules still exist in `src/` (and fully on the `main` branch) but are **not wired into the bot** on this branch. See [logic.md](logic.md) for the retired algorithm.

---

## 2. Project Goals

1. **Site-faithful DPS verdicts** — "which slot does this riven improve?" answered with the same numbers underframe.site shows
2. **Deterministic results** — fixed seeds and paired sampling: the same riven grades identically every run
3. **Community builds only** — verdicts are against underframe.site trusted builds, never bot-generated loadouts
4. **OCR data collection** — user-submitted corrections from screenshot OCR build a labeled dataset
5. **Fail-closed auth** — every command gated behind a whitelist; owner-only management

---

## 3. Directory Layout

```
riven pc/
├── .env                          # DISCORD_TOKEN, OWNERUID, DEVPASS (gitignored, never commit)
├── requirements.txt              # Bot deps: discord.py, requests, OCR stack
├── README.md                     # User-facing: setup, commands, how the sim works
├── architecture.md               # System design, data flow, sim architecture
├── logic.md                      # Retired pricing algorithm (main branch)
├── info.md                       # ← THIS FILE: comprehensive agent onboarding
│
├── src/                          # ALL source code (run from this directory)
│   ├── bot.py                    # Discord bot — commands, auth gate, executors, embeds
│   ├── ocr.py                    # OCR parsing: preprocess → stats/rolls/MR extraction
│   ├── ocr_engine.py             # OCR engine init: PaddleOCR v5 → RapidOCR → EasyOCR
│   ├── grading.py                # GradeCalculator — dispo-aware stat grades
│   ├── underframe.py             # underframe.site /api/data cache + community build lookup (+ builds.db fallback)
│   ├── overframe.py              # Ninjase-build importer (manual sweep → data/builds.db)
│   ├── underframe_sim.py         # DPS sim driver: assets, riven conversion, Node subprocess
│   ├── trash_detector.py         # Trash gate: stat-weight scoring + WFM base-value price
│   ├── sim_runner.js             # Node runner — site's script.js + wasm behind a DOM shim
│   │
│   └── legacy pricing (on disk, not wired into the bot; full on main):
│       inference.py, price_checker.py, model_formula.py, model_export.py,
│       features.py, pricing.py, trash_cache.py, train.py,
│       prepare_training_data.py, build_market_stats.py, dispo_fetcher.py
│
└── data/                         # ALL data files
    ├── locked_mods.json          # Mods never offered as riven swaps: bare name = all weapons, {"mod","weapons"} = scoped
    ├── underframe_data.json      # underframe.site /api/data bundle (24h TTL, gitignored)
    ├── underframe_assets/        # script.js, dps_calculator.js/wasm, version stamp (gitignored)
    ├── dispo.json                # Weapon disposition values
    ├── weapons.json              # Weapon catalogue: URL name, display name, type, incarnon flag
    ├── stat_aliases.json         # Stat abbreviation → API name
    ├── stat_weights.json         # Stat weights (positive_weight, negative_weight, harmless) — grading + trash gate
    ├── trash_exceptions.json     # Trash-gate exemptions per weapon: {"Weapon": {"negatives": [...], "positives": [...]}}
    └── Rolls & Resources - Rolls(1).csv  # Community guide fallback (live Google Sheet CSV is fetched every 5 min)
```

---

## 4. Module Reference

### 4.1 Runtime Modules (used by the bot)

#### `bot.py` — Discord Bot
- **Size**: ~1,100 lines
- **Dependencies**: discord.py, requests, ocr, ocr_engine (via ocr), grading, underframe, underframe_sim, trash_detector, wfm_auction
- **Entry point**: Run with `python bot.py` from `src/`
- **Executors**: two thread pools — `_executor` (OCR, max_workers=2) and `_sim_executor` (DPS sims, max_workers=2, `thread_name_prefix="sim"`). The sim pool is separate so a slow sweep never queues behind OCR.
- **Authorization**: all commands are open to everyone. `/stats` is owner-only (`_is_owner` compares `interaction.user.id` to `OWNERUID` from .env; empty OWNERUID denies everyone). `/devbis` is builder-only (`_is_builder` — `BUILDERUID` from .env, owner always allowed; fails closed). Raw user IDs are never written to disk — `/stats` stores only salted HMAC-SHA256 hashes (`data/stats.json`).
- **Commands**:
  - `/appraise <image|url> [invisible] [dev]` — `url` is an image URL or a **warframe.market auction link** (`warframe.market/auction/<24-hex id>` → `wfm_auction.fetch_auction_riven` reads the v1 entry API into the same OCR-shaped dict — weapon from `weapon_url_name` via weapons.json, positives/negative from `attributes` with WFM→canonical slug aliases, `mod_rank`/`mastery_level`/`re_rolls`; no image, no thumbnail; errors are ephemeral user-facing messages). **dev mode (2026-10-01):** optional password field compared to `DEVPASS` (.env); wrong/missing password → silent ephemeral "Permission denied." and nothing else runs. **Non-dev (default):** trash reasons name the stat plus a fix suggestion (no weights), and the embed shows no sim warnings. **Dev:** trash reasons carry weights + sim warnings shown (as before). Otherwise — OCR → **trash gate** (`detect_trash`: any bonus ≤2 / curse ≥9 on stat_weights, no negative stat, or 2 positives only (2p1n) unless the roll-guide CSV blesses the combo — reasons suggest fixes from the CSV's best stats (`+Ammo Maximum <- suggested stat: TOX`, `-Status Chance <- suggested negative: Z`, 2p1n → 3p1n) → "worth base value" note + cheapest WFM online price + `TrashNoteView`, grades/sim skipped) → grades embed immediately → sim in `_sim_executor` → `edit_original_response` with the final embed + `BuildSelectView` (dropdown when ≥2 builds, capped at 25). Dropdown select re-runs `underframe_sim.appraise` for the picked build and edits the same message. Revealing a trash riven attaches a "Back to Trash Verdict" button to the revealed view. Dev state threads through `TrashNoteView`/`BackToTrashButton`/`BuildSelectView` so reveal/dropdown/back all honor it. **Fire Mode dropdown (2026-10-01):** when the sim reports ≥2 `fire_modes`, the view also gets a Fire Mode select (default = the mode actually simmed); picking one re-runs the sim for the current build with `fire_mode` set — no per-weapon hardcoded exceptions (slam melees like Magistar just get picked from the dropdown). Build changes re-sim with the selected fire mode; the view works with the fire select alone (1 build, ≥2 modes).
  - `/bis <weapon> [invisible]` (2026-10-17) — best-in-slot roll from `data/bis.json` (community data): Best Combination (some weapons have two — one per line), Negative, Replacement, Note; attribution in the embed's last field as a masked link to the profile (embeds render no mentions; footers render no markdown links): `data gathered from <@631020173972865034> / bestinslots`. The weapon field is required and autocompletes from `data/weapons.json` (438 displays). Matched by weapon family — a "Sobek" entry covers "Kuva Sobek" (same `_family_name` logic as trash_exceptions). Weapons with no entry get "No BiS data for this weapon yet." Temporarily guild-scoped to `BIS_GUILD_ID` until bis.json is mostly filled, then global again.
  - `/devbis <weapon> <update|create> <first> <negative> <replacement> [note] [second]` (2026-10-17) — builder-only (`_is_builder`: `BUILDERUID` from .env, owner always allowed; fails closed). Registered only in `BIS_GUILD_ID` (guild-scoped) and admin-only there — discord.py 2.7's `tree.command` has no `default_member_permissions`, so `_restrict_devbis` PATCHes it via the API after sync (non-fatal). `on_ready` syncs the guild explicitly — bare `tree.sync()` only syncs global commands in this discord.py. Writes `data/bis.json` directly: `update` requires the entry to exist, `create` requires it not to (typo guard), exact name only (no family fallback — variant rows are created explicitly). A `second` combination stores `best_in_slot` as a two-line list. `/bis` caches are refreshed on write.
  - `/stats [invisible]` — owner-only usage stats: unique users + rivens appraised, persisted in `data/stats.json` (2026-10-22 — survives restarts; user IDs only as salted HMACs, salt in `data/stats_salt.txt`, both gitignored).
- **Context menu**: "Price Check Riven" — right-click image → OCR → `_build_ocr_embed` readout.
- **Embeds**: `_build_grade_embed` (grades only), `_build_appraise_embed` (title = build name, hyperlinked to its underframe.site page when the sim returns a `build_url`, description = weapon • MR • rank • rolls, "Grades" field, per-scenario "Best slot (conditionals)" fields via `_best_slot_value` — the fire-mode name is appended when the sim reports one). A **Show non conditional verdict** button (`NoConditionalsButton`) swaps every field to the "Best slot (no conditionals)" pass and back. Family builds add "• family build: Kuva Sobek".
- **Grade computation** (`_compute_grade_letters`): rank = `mod_rank` (0-8, rank 0 preserved; 8 only when missing), **never `mr`** (mr is the MR requirement, not the riven rank). `_ocr_mod_rank` is shared by the grade/appraise/trash embeds.

#### `ocr.py` — Riven Screenshot OCR
- **Size**: ~1,400 lines
- **Dependencies**: PIL, cv2, numpy, ocr_engine (RapidOCR/EasyOCR/PaddleOCR)
- **Key function**: `process_riven_image(image_bytes)` → `{weapon, positives[], negative, rolls, mr, mod_rank, needs_review, review_reasons, confidence}` (or `{error: …}`)
- **Pipeline**: preprocess (grayscale → bilateral filter → adaptive Gaussian threshold → upscale) → OCR engine → 4 regex tiers for stat matching → weapon fuzzy matching → roll/MR extraction → post-processing (missing decimal fix, leading-digit strip, max-3-positives reclassification, overlapping line dedup, stat name resolution) → secondary scan of the bottom 20% for the roll counter → reroll-icon strip (2026-10-17: the square icon left of the roll counter sometimes fuses with the number — `_strip_reroll_icon` re-reads the digits to its right and adopts them when they match the tail of the original)
- **Review flags**: weapon not found, <2 positives, no negative, all values <10%, unresolved stat names, implausible values (>500%), low confidence

#### `ocr_engine.py` — OCR Engine Init
- **Dependencies**: PaddleOCR v5 → RapidOCR → EasyOCR (tried in order; all normalize to `[(bbox, text, confidence), …]`)
- **Details**: model names pinned (PP-OCRv5 mobile det/rec), images downscaled above 900px max dimension, models dir under project root

#### `grading.py` — Grade Calculator
- **Class**: `GradeCalculator` — loads dispo.json at init
- **Dispositions (2026-10-22 patch)**: every weapon is 1.2 — `DISPOSITIONS_FLATTENED` overrides all sources (dispo.json values + the live export overlay) with `RIVEN_DISPOSITION = 1.2`; flip the flag when dispositions diverge again
- **Grades normalize stats** across weapons and dispositions:
  ```
  normalized = raw_value × 9.0 / (rank + 1)    # for rank != 8
  expected = base_value × disposition × bonus_malus
  grade_pct = (|normalized| / expected − 1.0) × 100   # positives
  grade_pct = (1.0 − |normalized| / expected) × 100   # negatives
  ```
- **Grade letters**: S (≥9.5%), A+ (7.5-9.5%), A (5.5-7.5%), A- (3.5-5.5%), B+ (1.5-3.5%), B (−1.5 to 1.5%), B- (−3.5 to −1.5%), C+ (−5.5 to −3.5%), C (−7.5 to −5.5%), C- (−9.5 to −7.5%), F (< −9.5%)
- **Used by**: the grades embed in `/appraise`, and the legacy pricing feature pipeline (main branch)

#### `underframe.py` — underframe.site Data
- **Fetches**: `https://www.underframe.site/api/data` (weapons, mods, trusted builds, riven stat tables) → `data/underframe_data.json`, 24h TTL, `force_refresh` on sim-asset version change
- **Build lookup** (`get_trusted_builds`): exact `itemName` match first, then builds whose item shares the **riven core** (family builds, e.g. Sobek riven → Kuva Sobek build); bundle order preserved. **Ninjase fallback (2026-10-05)**: when the community has no builds, cached imports from `data/builds.db` serve the same exact-then-family ordering, by overframe score. Reads are mtime-cached, so a re-import is picked up without a bot restart.
- **`get_default_build`**: first trusted build (bundle order — deliberate, per user decision)
- **`get_heuristic_build`**: generates a meta-template from weapon stats — **present but no longer used by the bot** (community builds only)
- **`_riven_core(name)`**: strips variant prefixes/suffixes (Kuva, Tenet, Prime, Vandal, …) to get the riven family

#### `overframe.py` — Ninjase Build Importer (manual tool, not bot code)

- **Purpose**: weapons underframe.site has no community builds for break `/appraise` ("No community build" → sim skipped). This sweep imports **Ninjase's** overframe.gg builds (author id 2890 — the ONLY creator trusted for import, user decision) for exactly those weapons, converted to the site's build dict and cached in `data/builds.db`; `underframe.get_trusted_builds` falls back to the cache.
- **Run manually**: `cd src && python overframe.py --import [--cap N] [--force]`. The bot never imports overframe itself — `tls_client` (JA3 impersonation, Cloudflare gate) is imported lazily inside the importer.
- **Data path** (all verified live): overframe's API list filters are silently ignored and HTML sits behind a Cloudflare challenge, so the importer (1) resolves the webpack runtime chunk map from the homepage → `db/items`/`db/mods` chunk hashes on static.overframe.gg (no Cloudflare), (2) scans the score-ordered global builds list (Ninjase's whole catalogue is in the top ~5.5K rows; cap 20K), (3) fetches each build via `/api/v1/builds/{id}/` (retry ×6, 8s backoff — the API 403s intermittently).
- **Conversion**: slot layouts verified against live builds — guns 1-8 mains / 9 exilus / 10 arcane; melee 1-8 mains / 9 stance / 10 exilus / 11 arcane. Riven slots dropped (the sweep fills them with the user's riven). Incarnon default from title heuristic: "INCARNON" → Incarnon Form; "IncarnOFF" titles stay off (fire-mode dropdown can override). `source_url` = the overframe build page (the embed title links there instead of a bogus underframe slug). Catalogue cache `data/overframe_assets/of_catalogs.json`, 7d TTL.
- **Coverage report**: the sweep prints uncovered-vs-imported counts, conversion warnings (unknown mods/arcanes), and weapons still uncovered.

#### `underframe_sim.py` — DPS Sim Driver
- **Constants**: `ASSET_DIR = data/underframe_assets`, `VERSION_TTL = 3600`, `SAMPLES = 20`, `SEED_BASE = 20260924` (fixed for determinism), `SIM_TIMEOUT = 120`, `SIM_RUNNER = src/sim_runner.js`
- **`ensure_assets(force=False)`**: downloads `script.js`, `dps_calculator.js`, `dps_calculator.wasm` from the site's `/static/`, keyed by `/api/version` — `*.tmp` + `os.replace`, stale assets stay usable on fetch failure, cold cache with no assets raises a friendly `RuntimeError`; version change also refreshes `underframe_data.json`
- **`run_sim(request, timeout=120)`**: Node subprocess, JSON on stdin/stdout; non-zero exit / bad stdout / timeout → `SimError(stage, detail)`
- **`appraise(weapon, ocr_result, *, samples, build=None, fire_mode=None)`**: THE single entry point for the bot. Builds the riven, scenarios, and request; returns `{ok, build_title, build_source, riven_type, fire_mode, fire_modes, scenarios, warnings, missing_mods, timing_ms}` or `{ok: False, reason: no_build|no_stats|sim_error, detail}`. `fire_mode` names the fire mode to sim ("Slam Attack", "Incarnon Form", …) — the runner returns the weapon's available `fireModes` so the bot can offer a Fire Mode dropdown.
- **`build_riven_mod(weapon, ocr_result)`** → (riven | None, warnings): OCR api_name → site riven-stat name via `STAT_NAME_MAP`; `_stored_value` converts card values to site fractions; disposition is the patched constant 1.2 (2026-10-22 flatten — mirrors the site's `RIVEN_DEFAULT_DISPOSITION`), rank = `mod_rank` or 8; unknown/unreadable stats → warning + drop; None when nothing survives
- **Incarnon default (2026-09-28)**: sends `request["fireMode"] = "Incarnon Form"` when `build["incarnon"]["evolution_1_active"]` — the runner falls back gracefully if the weapon lacks that mode
- **Fire-mode dropdown (2026-10-01)**: an explicit `fire_mode` wins over the incarnon default. The runner validates it against the weapon's `mode_name` list, warns + falls back if unknown, and returns `fireMode`/`fireModes` in the response. The stance-combo selection was moved into `runVariant` so it follows the actual mode — a Slam Attack run pairs with the stance's Slam combo (verified: Magistar Normal Attack 35.8k → Slam Attack 216.1k baseline).

#### `trash_detector.py` — Trash Gate + WFM Base Value

- **`detect_trash(ocr_result, weapon, show_weights=False)`** → `(is_trash, reasons)`: any bonus with `positive_weight <= 2`, curse with `negative_weight >= 9` (data/stat_weights.json), or no negative stat parsed at all (2026-10-13 — every riven has one; a missing one means OCR dropped a line; `"error"` results skip this) → trash. `show_weights` (dev mode) appends `(weight N)` to each reason. api_name → weights-key normalization: unquote + aliases (`damage` → base damage, `initial_combo` → `channeling_damage`, `heavy_attack_efficiency` → `channeling_efficiency`); unmapped stats skipped. Stats with no `negative_weight` can't roll negative → curse check skips them (user decision 2026-10-01).
- **Weapon exceptions (data/trash_exceptions.json, 2026-10-01):** `{"Weapon": {"negatives": [...], "positives": [...]}}` — stats listed for the OCR'd weapon never trigger trash for it (weapons that thrive on -CC: Laetum, Phenmor, Felarx, Verglas). Matching is case/space/underscore/hyphen-insensitive and by family (2026-10-05 — "Sobek" covers "Kuva Sobek", "Strun" covers "Strun Prime"), and stat keys accept any spelling (`damage` == `base_damage_%2F_melee_damage`). Exception shields only that stat — other junk stats still flag. Missing/corrupt file → no exceptions.
- **`fetch_cheapest_online(weapon_display)`** → int|None: warframe.market `/auctions/search?type=riven` sorted price_asc; **online/ingame sellers ONLY** (no offline fallback — offline sellers are usually the cheapest, so the filter is load-bearing); min of buyout/starting price. Requests send `WFM_HEADERS` with a descriptive User-Agent (WFM rules require an identifiable client; the default requests UA gets a Cloudflare 403 and browser impersonation gets empty results). Display→slug via data/weapons.json (`Ax-52` → `ax_52`); variants (Kuva/Tenet/Coda/Prime/etc.) resolve to WFM's base riven-family slug validated against the cached `/v2/riven/weapons` manifest (`Kuva Sobek` → `sobek`, `Braton Prime` → `braton`, `Dark Split-Sword` → `dark_split_sword_(dual_swords)`). None on timeout/error/no online listings.

#### `wfm_auction.py` — warframe.market Auction Link
- **`auction_id_from_link(text)`** → 24-hex id or None: regex `/auction/([a-f0-9]{24})` on the lowercased string (works for locale prefixes, query strings, trailing slashes, scheme-less links).
- **`fetch_auction_riven(auction_id)`** → OCR-shaped riven dict: `GET https://api.warframe.market/v1/auctions/entry/<id>` with `WFM_HEADERS`; raises `ValueError` with a user-facing message on timeout/non-200/malformed payload/non-riven auction. `weapon` = weapons.json display for `item.weapon_url_name` (WFM riven family slug, e.g. `harmony` → `Harmony`; title-case fallback for the ~25 kitgun/zaw part slugs not in weapons.json). `positives`/`negative` split on `attributes[].positive`; WFM slugs that differ from our canonical names are aliased in `_STAT_ALIASES` (`recoil` → `weapon_recoil`, `blast` → `blast_damage`, `damage_to_*` → `damage_vs_*`, `heavy_attack_wind_up_speed` → `heavy_attack_windup_speed`, `slam_attack_damage` → `slam_damage`, `melee_damage_on_heavy_attack` → `heavy_attack_damage`, `magazine_reloaded_s_when_holstered` → `magazine_reload_while_holstered`). Values are card values at the listed `mod_rank` (0-8; unranked auctions keep rank 0 end to end). WFM's sign convention matches OCR's (recoil curse arrives positive in the negative bucket).

#### `sim_runner.js` — Node Runner
- **One process per command**, JSON request on stdin → one JSON object on stdout; errors as JSON with exit 1
- **Loads** the site's `script.js` (strip the line-1 `import`) via `vm.runInThisContext` behind a DOM shim (inert Proxy elements, `document` stub, `window = globalThis`, localStorage, navigator, fetch→404, no-op listeners), then populates `AppState` from the `/api/data` bundle
- **Per variant** (baseline + one per main slot, ×2 conditional passes, ×N scenarios):
  1. `AppState.activeConditionals` / `externalStatuses` / `externalBuffs` synced from the build (the site reads external buffs from AppState — without this sync ext_serration/Nourish are silently dropped)
  2. `getStatsForBuild` → `weaponStats`, `getConditionalStats` → `conditionalStats`
  3. Fire mode: `req.fireMode` override when the mode exists in `weaponStats`, else `fire_modes[0]` (+ one warning per request on unknown modes)
  4. Wasm input: `maxTime 5`, `selectedStanceCombo` for Melee (real stance pattern), `initialCombo` capped (220 = 12×, from `getInitialCombo` + conditionals), `useAccurateAmmo`
  5. `cache_app_state` static-token protocol (blank static state uploaded once; variants send only conditionalStats)
  6. `Module.seed_rng((seedBase + i) >>> 0)` — same seed set per variant → 20 samples
- **Response**: `scenarios[]` with `{label, faction, baseline: {dps, sd, cvPct, samples, modeName}, slots[], best|null, noConditionals|null}`, `missingMods`, `warnings`
- **Gotchas** (see §7): family builds get `build.itemName` retargeted to the OCR'd weapon; Melee mods must be padded to `[None, None] + mods` (stance, exilus, mains layout); heuristic builds need every array field filled (unguarded `includes()`)

---

## 5. Data Flow (End-to-End)

### /appraise
```
Discord attachment/URL → bytes → _executor:
  → ocr.process_riven_image() → {weapon, positives, negative, rolls, mr, mod_rank}
  (WFM auction link → wfm_auction.fetch_auction_riven() → same dict, no OCR)
→ grades embed sent immediately (GradeCalculator)
→ _sim_executor:
  → underframe.get_trusted_builds(weapon) (exact, then family; ≤25)
  → underframe_sim.appraise(weapon, ocr, build=builds[0])
      → build_riven_mod → scenarios → fireMode → run_sim(node sim_runner.js)
→ edit_original_response: appraise embed + BuildSelectView
  → dropdown select → appraise(…, build=picked) → edit again
```

### Context menu
```
Right-click image → OCR → OCR readout embed
```

---

## 6. Key Design Decisions (Why Things Are The Way They Are)

- **Run the site's own pipeline** — no Python reimplementation of Warframe math; the 46K-line script.js is executed headlessly. Verdicts are byte-identical to the site by construction.
- **Paired seeded sampling** — 20 samples per variant with identical seeds across variants; deltas are paired differences, immune to per-variant noise. Fixed `seedBase` → identical results across runs.
- **Static app-state cache** — the wasm input's static state is uploaded once; variants send ~9.4KB instead of ~60KB, ~4× faster.
- **Two conditional passes** — community builds store max-stack conditionals; the "no conditionals" pass must force `{isActive: false, stacks: 0, auto: false}` explicitly (auto-activation + incarnon defaults would otherwise reassert). The embed shows one pass at a time, toggled by a button.
- **Incarnon Form for incarnon builds** — the site's fire-mode dropdown has no DOM headlessly; the bot picks Incarnon Form when the build's incarnon is active, matching the number underframe.site displays.
- **External buffs synced** — External Serration / Nourish / primed statuses are read from AppState by the site; the runner mirrors the site's build-load sync.
- **Community builds only** — no generated builds; no build → sim skipped with a clear message.
- **Faction scenarios** — faction stats and build faction mods are zero vs other factions; per-faction scenarios on the site's own presets, plus a Corpus preset when Grineer is the only source.
- **No user data stored** — usage stats are in-memory only (reset on restart); no user IDs are written to disk anywhere.

---

## 7. Common Pitfalls & Gotchas

### Running from wrong directory
**Everything must run from `src/`**. Imports are flat (`from ocr import …`, not `from src.ocr import …`). `python bot.py` must be executed inside `src/`.

### .env is gitignored and must not leak
`.env` holds `DISCORD_TOKEN`, `OWNERUID`, and `DEVPASS` (dev-mode password for /appraise). Never print token/ID/password values — list key names only.

### sim_runner.js must mirror the site's build-load sync
The site copies `build.activeConditionals/externalStatuses/externalBuffs` into `AppState` on build load (script.js L12375-12383). If you add a stat source, check whether it's read from AppState or the build object — dropping it silently under-reports DPS (externalBuffs omission cost 9× on the Furis Thrax build).

### Family builds need itemName retargeting
The runner retargets `build.itemName = req.weapon` for family builds — without it the sim runs on the family weapon's stats (Kuva Sobek baseline ~51k instead of ~26.4k).

### Melee builds must be padded
Site Melee layout is `[stance, exilus, mains]`. Heuristic builds must pad mods to `[None, None] + mods` and include `arcanes/customFireModes/archon_shards/externalStatuses/customPolarities` arrays (the pipeline calls unguarded `includes()`).

### Riven stats must be site-format
The site stores fractions, not card values: `stored = signed_fraction / (dispo × (rank+1)/9)`. Use `build_riven_mod` — hand-built riven JSON produces wrong baselines (2M vs 41.25M on Dual Ichor).

### Determinism is load-bearing
`seedBase` must stay constant, and every variant must reuse the same seed set. If you change sampling, re-verify byte-identical output across two separate processes.

### Assets are version-keyed
`ensure_assets` ties downloads to `/api/version`; a version change refreshes both the sim assets and `underframe_data.json` (same deploy). Stale assets remain usable offline — never delete them mid-run.

### The dummy dies instantly for some builds
If a scenario's baseline `cvPct < 0.5`, the target dies almost instantly (0% variance) and slot deltas are degenerate — the driver appends a warning. Don't treat those verdicts as meaningful.

### OCR needs the image bytes, not a URL
Discord attachments expire. Download the bytes immediately when the interaction is received, pass them to the thread pool.

### Node subprocess on Windows
`text=True, encoding="utf-8"` for stdin/stdout; `PYTHONIOENCODING=utf-8` for test scripts hitting Greek paths.

---

## 8. Adding a New Feature

1. **Sim behavior** → `src/sim_runner.js` (Node side) and/or `src/underframe_sim.py` (request construction). Check the site's script.js for the equivalent UI/state path first — mirror it, don't invent.
2. **New bot command** → `src/bot.py`: follow the existing pattern (auth gate → defer → executor → embed). Add it to this file's command list and architecture.md's table.
3. **New data** → `src/underframe.py` if it comes from the site bundle, else a new data file + loader.
4. **Docs** → update the command tables in architecture.md and this file.

---

## 9. Discord Bot Deployment

```bash
cd src
python bot.py
```

**Requirements**: `.env` at project root with `DISCORD_TOKEN=…`, `OWNERUID=…` (owner-only `/stats`), and `DEVPASS=…` (/appraise dev mode; missing DEVPASS → dev field always denied).

**What happens on startup**:
1. OCR model pre-loaded (`init_ocr()` — non-fatal on failure)
2. In-memory usage stats initialized (no databases)
3. Slash commands + context menu synced to Discord
4. Prints "Logged in as {bot.user}"

**Bot needs no privileged intents**: slash commands and the message context menu deliver their data through interaction payloads, so the default (non-privileged) intents are enough.

**The bot will crash if**: DISCORD_TOKEN is missing. Everything else degrades with warnings.

---

## 10. External Services

| Service | Endpoint | Used By |
|---|---|---|
| underframe.site | `/api/data`, `/api/version`, `/static/*.js|wasm` | underframe.py, underframe_sim.py |
| Discord API | Gateway + REST | bot.py |
| Discord CDN | `cdn.discordapp.com` | bot.py (image download) |

---

## 11. Version History

| Date | Change |
|---|---|
| 2026-10-01 | Trash gate on /appraise: stat-weight scoring (any bonus ≤2 / curse ≥9) skips grades + sim, "worth base value" note + cheapest ONLINE warframe.market listing (offline disregarded), reveal/back buttons. |
| 2026-09-28 | Pricing removed from the bot (Iceblade crash pivot, 2026-09-24). Removed the generated/heuristic build — community builds only. Two conditional answers per scenario (conditionals on/off). |
| 2026-09-29 | Incarnon builds sim Incarnon Form (`fireMode` in the runner + `evolution_1_active` gate in appraise); external buffs (External Serration, Nourish) and primed external statuses synced to AppState; fire-mode name labeled in the embed. |
| 2026-09-24 | `/appraise` built: underframe.site stat pipeline + wasm combat sim in Node (sim_runner.js), slot sweep, faction scenarios, build dropdown. `/auth` whitelist management. |
| pre-2026-09 | ML price checker era — see [logic.md](logic.md) (still on `main`). |

---

## 12. Quick Reference for Common Tasks

**"The bot's DPS doesn't match the site for build X"**
→ Check three things in order: (1) is it the same build? (the bot defaults to the first bundle-order build — pick from the dropdown); (2) fire mode — incarnon builds sim Incarnon Form, the site's dropdown may be on Normal Attack; (3) external buffs — builds with External Serration/Nourish must show them in the sim. Dump the wasm input to compare.

**"The OCR keeps misreading stat Y"**
→ Add a variant to the alias tables in ocr.py, or a post-processing rule. Check which engine (PaddleOCR/RapidOCR/EasyOCR) produced the misread.

**"A 2p1n riven is flagged trash but the guide allows it"**
→ The bot fetches the community Google Sheet's CSV export every 5 minutes (`ROLL_GUIDE_URL` / `ROLL_GUIDE_TTL` in `trash_detector.py`), falling back to `data/Rolls & Resources - Rolls(1).csv` if the fetch fails: put `NONE` in one of the weapon's three positive columns of a roll row in the sheet (e.g. `CC | CD | NONE`) — the bot then blesses 2p1n rivens with the row's other two stats, matched by weapon family. No restart needed — it picks up edits within 5 minutes.

**"A command isn't showing up"**
→ Commands sync on `on_ready` — after a restart they can take a few seconds to appear. All commands are open to everyone.

**"The sim is slow"**
→ Node boot ~90ms, static app-state cache ~130ms, baseline 20 samples ~450ms, ~360-400ms per variant — a full sweep is ~2-4s. Cold-cache first run pays a one-time ~6MB asset download. OCR (1-4s) usually dominates end-to-end.

**"Assets won't download"**
→ Cold cache with underframe.site unreachable → friendly error, no traceback. Once cached, stale assets keep working for the same deploy version.

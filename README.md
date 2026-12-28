# Riven Appraisal Bot

Discord bot that grades Warframe riven mods from a screenshot, and — with `/appraise` — finds which mod slot the riven is worth replacing, via **DPS simulation**. The sim runs underframe.site's own stat pipeline (JavaScript) and Monte-Carlo combat engine (WebAssembly) inside a Node subprocess, so the bot's numbers match what underframe.site shows for the same build.

> **History:** this project used to be an ML price checker (XGBoost trained on ~76K listings). Riven pricing was retired after the 2026-09-24 market crash (Iceblade update) and the bot pivoted to appraisal. The old pricing system is unchanged on the `main` branch — see [logic.md](logic.md).

## Setup

```bash
pip install -r requirements.txt
```

Set your bot token and owner ID in `.env` (gitignored):

```
DISCORD_TOKEN=your_token_here
OWNERUID=your_discord_user_id
BUILDERUID=builder_discord_user_id
```

**Run from the `src/` directory** (imports use flat paths):

```bash
cd src
python bot.py
```

## Commands

All commands are open to everyone. `/stats` is owner-only (`OWNERUID` from `.env`); `/devbis` is builder-only (`BUILDERUID` from `.env`, owner always allowed) and only appears in the bis guild (guild-scoped, visible to its admins). `/bis` is temporarily guild-scoped to the bis guild too, until `data/bis.json` is mostly filled — then it goes global again.

### `/appraise <image|url> [invisible]`

The main command. Paste a riven screenshot, an image URL, or a warframe.market auction link (`https://warframe.market/auction/<id>` — read from the auction API instead of OCR):

1. OCR extracts weapon, stats, rolls, and MR (1-4s)
2. A **grades embed** goes out immediately (per-stat grade letters, dispo-aware)
3. In parallel, the bot fetches underframe.site's community builds for the weapon and runs a **DPS slot sweep**: baseline vs the riven swapped into every main slot, 20 seeded simulation samples per variant
4. The original message is edited with the final embed: build title (hyperlinked to the build's page on underframe.site), grades, and per scenario a **"Best slot (conditionals)"** verdict — e.g. `Slot 6 (Primed Point Blank) — +72.0% DPS\n26,432 → 45,452 DPS (Incarnon Form)`, or **"Your riven is not slottable."** A **Show non conditional verdict** button swaps every verdict to the build's conditional-free numbers and back.
5. A **build dropdown** (up to 25 community builds) lets you re-sim the riven against any other build for the weapon
6. A **fire-mode dropdown** (when the weapon has more than one mode) re-sims in any mode the site exposes — Normal Attack, Slam Attack, Incarnon Form, … — so slam-based melees get their real number instead of a hardcoded exception (the stance combo follows the chosen mode)

**Trash gate:** before grades, the riven's stats are scored against `data/stat_weights.json` — any bonus with weight ≤ 2, a curse with weight ≥ 9, or no negative stat at all (every riven has one — OCR missed its line) marks it trash. A 2-positive (2p1n) riven is trash too, unless the roll guide's CSV entry blesses that exact combo (a `NONE` in one of the weapon's positive tiers — e.g. Ogris `MS | DMG* | NONE`). Each reason in the note names the fix from the guide's best stats: a worthless bonus suggests the best stat the riven lacks (`+Ammo Maximum <- suggested stat: TOX`), a bad curse suggests the guide's best negative, and the 2p1n line says `could be 3p1n`. Trash rivens get a single note: **worth base value**, plus the cheapest warframe.market listing for that weapon's riven from **online sellers only** (offline disregarded), a **Show Appraisal Anyway** button (runs the full grades + sim), and a button back to the trash verdict. **Weapon exceptions:** `data/trash_exceptions.json` exempts stats per weapon — e.g. −Critical Chance never flags trash on Laetum/Phenmor/Felarx/Verglas, which thrive on non-crits. Exceptions match by weapon family — a Sobek entry covers Kuva Sobek, Strun covers Strun Prime.

The embed shows a field for every scenario: the default Grineer dummy, plus one per faction the riven or the build cares about — a `Damage vs. Corpus` riven or a Bane/Cleanse mod runs that faction's preset too. A Grineer-only source gets a Corpus preset as the non-matching dummy (the default Grineer dummy is its matching test). Incarnon builds are simmed in **Incarnon Form** (labeled in the field) — that's the number underframe.site displays.

**Dev mode:** an optional `dev` field takes the developer password (`DEVPASS` in `.env`). Wrong password → "Permission denied." and nothing else. Non-dev output is cleaned up: trash reasons name the triggering stat only (no weights), and sim warnings are hidden. Dev mode shows both, as before.

### `/bis <weapon> [invisible]`

Best-in-slot riven roll from `data/bis.json` (community data): the best combination (some weapons have two — one per line), the best negative, the mod it replaces, and a note. The required `weapon` field autocompletes from `data/weapons.json`; entries match by weapon family (a "Sobek" entry covers "Kuva Sobek"), and weapons without data get a "No BiS data for this weapon yet." embed.

### `/stats [invisible]`

Owner-only usage stats: unique users and rivens appraised. Counts persist in `data/stats.json` (gitignored) across restarts; user IDs are stored only as salted HMAC-SHA256 hashes — never raw (salt in `data/stats_salt.txt`, generated on first run).

### Context Menu: "Price Check Riven"

Right-click any message containing a riven screenshot → OCR → readout embed (nothing stored).

## How the Simulation Works

The bot **does not reimplement Warframe math** — it downloads underframe.site's actual `script.js` (46K+ lines of stat pipeline) and `dps_calculator.wasm`, loads them in a Node subprocess ([src/sim_runner.js](src/sim_runner.js)) behind a minimal DOM shim, and calls the site's own `getStatsForBuild` / `calculate_dps_wasm` functions.

- **Deterministic**: 20 Monte-Carlo samples per variant with the same seed set for every variant (paired sampling) — the same riven grades identically every run.
- **Builds**: the weapon's community builds from underframe.site (exact weapon first, then riven-family builds). No generated builds. For weapons underframe.site has no builds for, the bot falls back to cached **Ninjase** builds imported from overframe.gg ([src/overframe.py](src/overframe.py), cached in `data/builds.db` — the only creator whose builds are imported).
- **Riven conversion**: OCR values are converted to the site's stored fractions (`signed_fraction / (disposition × (rank+1)/9)`), using the patched 1.2 disposition — every weapon's riven disposition was flattened to 1.2 on 2026-10-22, matching the site's `RIVEN_DEFAULT_DISPOSITION`.
- **Fidelity details**: build external buffs (External Serration, Nourish), primed external statuses, initial combo, live combo counter, Blood Rush/Weeping Wounds/Gladiator scaling, and incarnon fire modes are all modeled exactly as the site models them.
- **Assets**: `script.js` + wasm cached in `data/underframe_assets/` (gitignored), re-checked against the site's deploy version hourly; `data/underframe_data.json` caches the mod/build database (24h).

See [architecture.md](architecture.md) for system design, [info.md](info.md) for the full onboarding doc, and [logic.md](logic.md) for the (retired) pricing algorithm.

## Project Structure

```
├── src/
│   ├── bot.py                    # Discord bot — /appraise, /bis, /devbis, /stats, context menu
│   ├── ocr.py                    # OCR parsing: preprocess → stats/rolls/MR extraction
│   ├── ocr_engine.py             # OCR engine init: PaddleOCR v5 → RapidOCR → EasyOCR
│   ├── grading.py                # GradeCalculator — dispo-aware stat grades
│   ├── underframe.py             # underframe.site data: community builds, riven stat tables
│   ├── underframe_sim.py         # DPS sim driver: asset cache, riven conversion, Node subprocess
│   ├── overframe.py              # Ninjase-build importer (manual sweep → data/builds.db)
│   ├── trash_detector.py         # Trash gate: stat-weight scoring + warframe.market base value
│   ├── sim_runner.js             # Node runner — site's script.js + wasm behind a DOM shim
│   └── …                         # Legacy pricing modules (inference.py, model_formula.py, …) — on main
├── data/
│   ├── locked_mods.json          # Mods the sweep never swaps (name = everywhere, or scoped per weapon)
│   ├── trash_exceptions.json     # Trash-gate exemptions: weapon → stats that never flag
│   ├── underframe_data.json      # underframe.site /api/data bundle (24h TTL, gitignored)
│   ├── underframe_assets/        # script.js + dps_calculator.wasm (gitignored)
│   ├── builds.db                 # imported Ninjase builds for uncovered weapons (committed — refresh with src/overframe.py)
│   └── …                         # Grade/OCR reference data (dispo, weapons, stat weights, CSV)
├── README.md
├── architecture.md               # System design & data flow
├── info.md                       # Comprehensive onboarding doc
└── logic.md                      # Retired pricing algorithm (main branch)
```

# Architecture

System design and data flow for the Riven Price Checker.

## Overview

```
                    ┌──────────────────┐
                    │   Discord / CLI   │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              │ weapon+stats │              │ image / WFM link
              │              │              │
     ┌────────▼─────────┐    │    ┌────────▼─────────┐
     │   price_checker   │    │    │      ocr.py       │
     │      bot.py       │    │    │   (OCR pipeline)  │
     └────────┬─────────┘    │    └────────┬─────────┘
              │              │              │
              │              │    ┌────────▼─────────┐
              │              │    │  collected_db.py  │
              │              │    │ (user valuations) │
              │              │    └──────────────────┘
              │              │
     ┌────────▼──────────────▼──────────────┐
     │       inference.py                    │
     │      (orchestrator)                   │
     └──┬──────┬──────┬────────────┬────────┘
        │      │      │            │
   ┌────▼─┐ ┌──▼──┐ ┌─▼──────────┐ ┌▼──────────┐
   │features│trash│ │ model_     │ │ warframe.  │
   │  .py  │cache │ │ formula.py │ │ market API │
   └───┬────┘ └─┬──┘ └─────┬──────┘ └───────────┘
       │        │           │
   ┌───▼───┐ ┌──▼───┐  ┌───▼────┐
   │grading│ │ wf.m │  │ 1,544  │
   │ .py   │ │ API  │  │ trees  │
   └───────┘ └──────┘  └────────┘
```

## Component Map

### Runtime (inference)

**Zero heavy dependencies.** The bot and CLI only need Python stdlib + requests.

| Module | Role | Dependencies |
|---|---|---|
| `inference.py` | Orchestrator: market rules → features → formula → grade adjustment | `features`, `trash_cache`, `model_formula` |
| `features.py` | Compute grade percentages, CSV tier alignment, weapon flags, negative-weight features | `grading`, `pricing` (for CSV parsing) |
| `grading.py` | Stat value → grade percentage (dispo-aware, rank-normalized) | stdlib + data files |
| `trash_cache.py` | Fetch + cache weapon trash prices from warframe.market API (online-only filter) | `requests` (HTTP) |
| `model_formula.py` | Evaluate 1,544-tree XGBoost ensemble in pure Python | `math` only |
| `pricing.py` | Stat name resolution, CSV parsing, data loading | stdlib + data files |
| `ocr.py` | Riven screenshot OCR: preprocess → RapidOCR → parse stats/rolls/MR | `PIL`, `cv2`, `numpy`, `rapidocr` |
| `collected_db.py` | Store user OCR submissions with valuations (SQLite) | stdlib |

### Training (offline)

**Requires xgboost, numpy, pandas, pyarrow.** Run locally to retrain the model.

| Module | Role |
|---|---|
| `prepare_training_data.py` | Load backup.db + marketbot.db → filter by trusted traders → remove flex/meme prices → output parquet |
| `features.py` | Compute all 32 features (29 numeric + 3 categorical) → output features.parquet |
| `train.py` | Load feature parquet → train XGBoost → save model.json + feature_config.json |
| `model_export.py` | Load model.json → parse JSON tree dump → generate model_formula.py |
| `build_market_stats.py` | Compute per-weapon market volume and price ceiling from training data |

## Data Flow

### Inference path

```
User input:  "/price torid cd=120 ms=80 dmg=240 -punc=65 rolls=5"
                    │
    ┌───────────────▼─────────────────────┐
    │  pricing.resolve_stats()            │
    │  "cd" → {api_name: "critical_damage", value: 120} │
    │  "-punc" → {api_name: "puncture", value: -65}    │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  Market rules (inference.py)        │
    │  • 3p1n → eligible for model        │
    │  • 2p0n/3p0n → trash floor only     │
    │  • 2p1n → check viable weapon set   │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  features.py: engineer_features()   │
    │  • grading.py → grade percentages   │
    │  • CSV parsing → tier alignment     │
    │  • stat_weights.json → neg weight   │
    │  • dispo.json → weapon disposition  │
    │  • weapons.json → incarnon flag     │
    │  • market_stats.json → vol/ceiling  │
    │  Returns: dict of 32 feature values │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  inference.py: _build_vector()      │
    │  • Numeric features → float         │
    │  • Categorical features → int code  │
    │  Returns: list of 32 floats         │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  model_formula.py: predict_log_price() │
    │  • Walk 1,544 trees                 │
    │  • total = sum(leaf_values)         │
    │  • return BASE_SCORE + total        │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  inference.py: finalize             │
    │  • price = expm1(log_price)         │
    │  • grade_mult = grade adjustment    │
    │    (triple-A: ×1.30, quad-A: ×1.50,│
    │     C- pos: ×0.82, C- neg: ×0.90)  │
    │  • floor = trash_api + stat_bonus   │
    │  • final = max(model × mult, floor) │
    │  • confidence: expm1(log ± RMSE)    │
    └───────────────┬─────────────────────┘
                    │
            Price + range + via
```

### `/price image` flow

```
User: /price image <attachment> [url] [invisible:true]
                    │
    ┌───────────────▼─────────────────────┐
    │  bot.py: _ocr_and_predict(bytes)    │
    │  (runs in ThreadPoolExecutor)       │
    │  • ocr.py → weapon, stats, rolls    │
    │  • inference.py → price prediction  │
    │  Returns: {ocr, price} dict         │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  bot.py: _build_beta_price_embed()  │
    │  • OCR summary + price estimate     │
    │  • Ephemeral by default (invisible) │
    └─────────────────────────────────────┘
```

### `/price wfm` flow

```
User: /price wfm <link> [invisible:true]
  e.g. https://warframe.market/auction/69f27f1bc735ec0520ebb561
                    │
    ┌───────────────▼─────────────────────┐
    │  bot.py: extract auction ID from URL │
    │  regex: /auction/([a-f0-9]{24})     │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  bot.py: _fetch_wfm_and_predict(id) │
    │  (runs in ThreadPoolExecutor)       │
    │  • GET /v1/auctions/entry/{id}      │
    │  • Parse attributes from JSON       │
    │  • inference.py → model prediction  │
    │  Returns: {prediction, listed_price,│
    │            seller, weapon, stats}   │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  bot.py: _build_wfm_price_embed()   │
    │  • Side-by-side: model vs listed    │
    │  • Color coded: green/red delta     │
    │  • Ephemeral by default (invisible) │
    └─────────────────────────────────────┘
```

### Context menu OCR flow

```
User: Right-click message → "Beta Test Price"
                    │
    ┌───────────────▼─────────────────────┐
    │  bot.py: price_check_riven()        │
    │  • Find image attachment in message │
    │  • Download bytes from Discord CDN  │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  ThreadPoolExecutor:                │
    │  _ocr_and_predict(image_bytes)      │
    │  • ocr.py: process_riven_image()    │
    │  • inference.py: predict_price()    │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  bot.py: _build_ocr_embed()         │
    │  • Green embed if clean             │
    │  • Orange embed if needs_review     │
    │  • "Submit Valuation" button        │
    └───────────────┬─────────────────────┘
                    │
    ┌───────────────▼─────────────────────┐
    │  User clicks "Submit Valuation"     │
    │  → ValuationModal opens             │
    │  → User types price estimate        │
    │  → collected_db.insert_submission() │
    └───────────────┬─────────────────────┘
                    │
        data/user_collected.db
        (weapon, stats, rolls, MR,
         user_valuation, image_url,
         ocr_confidence, needs_review)
```

### Training path

```
backup.db (forum listings)          marketbot.db (live buyouts)
    │                                    │
    ▼                                    ▼
prepare_training_data.py
    │  filter: user IN blacklist.txt (backup) / blackList(1).txt (marketbot)
    │  filter: price 5-100,000 (backup), 2,000-100,000 (marketbot)
    │  filter: flex/meme prices >50k (repeating digits, known meme numbers)
    │  clean: per-weapon IQR outlier removal
    │  holdout: 5% backup + 10% marketbot as test sets
    ▼
data/training.parquet (~76K rows)
    │
    ▼
features.py: engineer_features()
    │  compute all 32 features (29 numeric + 3 categorical)
    ▼
data/features.parquet
    │
    ▼
train.py
    │  XGBoost reg:squarederror
    │  log1p(price) target
    │  early stopping (50 rounds), best_iteration=1544
    ▼
data/model.json + data/feature_config.json
    │
    ▼
model_export.py
    │  parse JSON tree dump
    │  flatten to compact node lists
    │  generate pure-Python evaluator
    │  validate: formula vs JSON dump (max diff < 1e-8)
    ▼
src/model_formula.py (38.4 MB, stdlib only)
```

## Key Design Decisions

### 1. Pure-Python formula over XGBoost at runtime

**Why**: The bot must run in environments where installing xgboost/numpy is impractical. The ensemble is just arithmetic — 1,544 trees of depth-8 decision nodes.

**How**: `model_export.py` parses XGBoost's JSON dump, flattens each tree into a list of `[feat_idx, threshold, yes_child, no_child, missing_child]` nodes, and generates a single `predict_log_price()` function that walks all trees using only `math.isnan` and `isinstance`.

**Tradeoff**: The generated file is 38.4 MB. Memory usage is proportional (all trees in RAM). For 1,544 trees with ~200 nodes each, this is ~309K nodes — roughly 13-16 MB in Python objects. Acceptable for a bot.

### 2. API trash floor over hardcoded prices

**Why**: Trash prices vary by weapon (10p for Vulkar, 370p for Torid) and change with market conditions. Hardcoded floors quickly go stale.

**How**: `trash_cache.py` fetches the cheapest 3 online/ingame sellers per weapon from warframe.market API, averages them, and caches for 48 hours. Rate-limited to 1 request per 6 seconds (API limit: 10/min). Filters to online-only players for accurate prices.

### 3. Stat bonus on top of trash floor

**Why**: Even a "trash" riven with good community-recognized stats is worth more than one with random stats. The CSV community guide identifies best/second-best stats per weapon.

**How**: `features.py` indexes the CSV per weapon. For each positive stat, if it appears in the weapon's Best or Second tier, it counts toward the bonus. Bonus = 0, 50, 150, or 300 based on 0, 1, 2, or 3 matching stats.

### 4. Market rules before model

**Why**: The model was trained on 3p1n listings (73% of data). It doesn't learn that 2p0n is worthless — it never sees enough examples. Hard rules prevent the model from hallucinating prices for invalid configurations.

**How**: Pattern-based routing in `inference.py`:
- 2p0n / 3p0n → trash floor (no negative = no buyer)
- 2p1n → model only for ~40 weapons where median 2p1n price > 500p
- 3p1n → model, with trash floor as lower bound

### 5. Grade percentages as features over raw stat values

**Why**: Raw stat values are meaningless across weapons — 120% crit damage on Torid means something very different from 120% on Vulkar. Grades normalize by disposition, base value, and bonus/malus, making them comparable.

**How**: `grading.py` computes `grade_pct = (|normalized_value| / expected - 1.0) * 100`. The expected value accounts for the weapon's disposition and the pattern's bonus/malus multiplier. A grade of +5% means the stat is 5% above expected — regardless of weapon.

### 6. Negative weight features

**Why**: Not all negative stats are equal. -critical_chance on a Phenmor (0% base CC) is harmless — maybe even desirable. -critical_damage on Torid kills the riven. The model needs to know which negatives are deal-breakers.

**How**: Five features derived from `stat_weights.json`:
- `neg_weight` (0-10): Universal severity of the negative stat
- `neg_kills_riven`: Neg weight ≥ 9 AND not a weapon-specific exception AND not in CSV best-neg tier
- `neg_good_for_weapon`: Neg IS in the weapon's CSV best negative tier (community-preferred negative)
- `neg_impact`: Interaction term — `neg_weight` scaled by how many positives match CSV best tiers (a bad neg only matters when the positives are worth protecting)
- `neg_is_harmless`: stat_weights `harmless` flag (Impact, Zoom, Finisher damage)

Weapon-specific exceptions: Felarx, Phenmor, and Laetum have 0% base critical chance — `-critical_chance` is irrelevant for them and does NOT kill the riven.

### 7. Dual-source training data

**Why**: `backup.db` (forum listings) provides volume; `marketbot.db` (live buyout scans) provides high-end coverage. Using both gives the model better range across the price spectrum.

**How**: backup.db data filtered by `blacklist.txt` (2,472 certified traders); marketbot.db filtered by `blackList(1).txt` (2,350 certified traders, 256 overlap). Marketbot data only used for listings ≥2,000 platinum to focus on high-end signal.

### 8. Grade-based price adjustment

**Why**: The model treats grade percentages as continuous — a B vs B+ difference produces a price delta even though buyers don't differentiate mid-range grades. Only extremes matter: triple-A unlocks god-roll premium, C- or worse drags price down.

**How**: `_compute_grade_multiplier()` in inference.py applies post-model corrections:
- Triple A (all 3 positives ≥ A-): ×1.30 boost
- Quad A (triple A + neg ≥ A-): ×1.50 cumulative
- Each positive C- or worse: ×0.82 penalty (stacks, floors at ×0.40)
- Negative C- or worse: ×0.90 milder penalty

### 9. Dead stat filtering in grades

**Why**: An A-grade on a dead stat (status_duration, zoom, impact, etc.) shouldn't unlock triple-A pricing. A Torid CC/MS/SD with all A's is a 2-stat riven, not a god roll — SD does nothing on beam weapons.

**How**: Stats with `positive_weight: 0` in stat_weights.json are excluded from grade multiplier calculations. They don't count toward triple-A, and their bad grades don't penalize. 19 stats are classified as dead (positive_weight=0): slide crit, IPS damage types, faction damage, status duration, ammo, magazine, reload, punch through, projectile speed, recoil, zoom, combo duration, finisher, heavy efficiency, combo count chance.

### 10. User whitelist for bot access

**Why**: The bot runs on a shared Discord server. Not everyone should have access to the pricing model.

**How**: `data/allowed_users.json` contains a `user_ids` array. Every slash command and context menu action checks `_is_allowed()` before executing. Unauthorized users get a silent ephemeral "Not authorized." response. No crash, no log spam.

### 11. Price check logging

**Why**: Every PC command produces valuable data — weapon, stats, predicted price, pricing path. Without logging, this data is thrown away after the embed is sent.

**How**: `collected_db.insert_price_check()` writes a row to the `price_checks` table in `user_collected.db` for every `/price image`, `/price wfm`, and `Beta Test Price` invocation. Fields include weapon, all stats, predicted price, confidence bounds, pricing path (`via`), WFM listed price + seller (for wfm source). Fire-and-forget — errors are silently caught.

### 12. Flex/meme price filtering

**Why**: Sellers post joke prices (99,999, 66,666, 80,085, 69,420, etc.) that aren't real transactions. Training on them teaches the model that these are valid prices, poisoning high-end predictions.

**How**: Any listing strictly above 50,000p is checked for: repeating digits (55555, 77777, etc.), known meme numbers (69420, 80085, 42069), and 5-digit all-same-digit patterns. Real prices above 50k that don't match these patterns are kept. This doubled high-end R² from 0.257 to 0.584.

## Model Architecture

| Parameter | Value |
|---|---|
| Algorithm | XGBoost (gbtree) |
| Objective | reg:squarederror on log1p(price) |
| Trees | 1,544 (best iteration, early stopping at 50 rounds) |
| Max depth | 8 |
| Learning rate | 0.05 (baked into leaf values) |
| Features | 29 numeric + 3 categorical = 32 total |
| Missing handling | Native (NaN-aware splits) |
| Base score | 6.933 (mean log1p price in training data) |

### Model Performance

| Metric | Value |
|---|---|
| R² | 0.645 |
| MAE | 1,034 platinum |
| RMSE | 3,627 platinum |
| RMSE (log) | 0.716 |
| Within ±10% | 26% |
| Within ±20% | 40.5% |
| Within ±50% | 68.2% |
| Training rows | 60,934 |
| Test rows | 15,234 |

### Top Features by Gain

| Feature | Gain | Role |
|---|---|---|
| pattern | 126 | Structural (2p1n vs 3p1n) |
| has_neg | 74 | Structural (neg presence) |
| neg_kills_riven | 44 | Negative severity |
| is_collector_roll | 40 | cc+cd+ms trinity |
| weapon | 38 | Weapon identity |

### Tree Encoding

Each tree in `model_formula.py` is a flat list where index = node ID:

```
Node types:
  [-1, leaf_value]                          # Leaf node
  [feat_idx, threshold, yes, no]            # Split (missing → yes)
  [feat_idx, threshold, yes, no, missing]   # Split (missing ≠ yes)

Threshold types:
  float     → numeric split: go yes if val < threshold
  tuple     → categorical split: go yes if int(val) in threshold
```

## Data Files

| File | Role | Freshness |
|---|---|---|
| `data/model.json` | Trained XGBoost model | Static (retrain) |
| `data/feature_config.json` | Feature list, category encodings, metrics | Static (retrain) |
| `data/trash_cache.json` | Weapon trash prices from wf.m API | 48h TTL |
| `data/dispo.json` | Weapon dispositions (0.50-1.55) | Manual update |
| `data/weapons.json` | Weapon catalogue (types, incarnon flags) | Manual update |
| `data/stat_aliases.json` | Stat abbreviation → API name | Static |
| `data/stat_weights.json` | Universal stat weight multipliers + harmless flags | Static |
| `data/market_stats.json` | Per-weapon market volume & price ceiling | Static (retrain) |
| `data/Rolls & Resources - Rolls(1).csv` | Community best-stat guide per weapon | Manual update |
| `data/blacklist.txt` | Trusted trader allowlist (backup.db, 2,472 names) | Manual update |
| `data/blackList(1).txt` | Trusted trader allowlist (marketbot.db, 2,350 names) | Manual update |
| `data/backup.db` | Source riven database — forum listings (~6.5M rows) | Static snapshot |
| `data/marketbot.db` | Source riven database — live buyout scans | Static snapshot |
| `data/user_collected.db` | User OCR submissions with valuations + price check logs | Append-only at runtime |
| `data/weapon_popularity.json` | Per-weapon rolled riven counts (6.47M listings) | Regenerate on data refresh |
| `data/allowed_users.json` | Discord user ID whitelist for bot access | Manual update |
| `data/training.parquet` | Clean combined training data | Regenerate on retrain |
| `data/features.parquet` | Feature matrix for training | Regenerate on retrain |
| `data/test_backup.parquet` | 5% holdout from backup.db | Regenerate on retrain |
| `data/test_marketbot.parquet` | 10% holdout from marketbot.db | Regenerate on retrain |

## External Dependencies

| Service | Purpose | Rate Limit |
|---|---|---|
| warframe.market API | Trash floor prices + WFM auction lookup | 10 req/min (we obey 6s delay) |
| Discord API | Bot gateway | Standard bot limits |
| RapidOCR | ONNX-based OCR engine (no GPU, no PyTorch) | N/A (local) |
| EasyOCR | PyTorch fallback if RapidOCR unavailable | N/A (local) |

## Discord Bot Commands

| Command | Type | Description |
|---|---|---|
| `/price weapon stats` | Slash | Predict price from weapon + stats text |
| `/price image <attachment> [url] [invisible]` | Slash subcommand | OCR screenshot or URL → predict |
| `/price wfm <link> [invisible]` | Slash subcommand | Fetch WFM auction → predict vs listed |
| `/stats [invisible]` | Slash | Model statistics |
| `Beta Test Price` | Context menu | Right-click riven screenshot → OCR + predict |

All commands accept `invisible: bool = True` (defaults to ephemeral response). All commands are gated behind `data/allowed_users.json` — unauthorized users receive a silent rejection.

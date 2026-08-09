# Project Info — Riven Price Checker

> **Purpose:** This file provides everything another agent (or developer) needs to understand this project, make changes, and avoid breaking things. Read this before touching any code.

---

## 1. What This Project Is

An ML-based **Warframe Riven mod price checker**. Given a weapon name and riven stats (or a screenshot, or a warframe.market auction link), it predicts the market price in platinum.

**Two interfaces:**
- **Discord bot** — slash commands for users (`/price image`, `/price wfm`, `/price weapon stats`, `/stats`), plus a right-click context menu for OCR
- **CLI** — `python src/price_checker.py <weapon> <stats>` for terminal use

**The model** is XGBoost regression (1,544 trees, 32 features) trained on ~76,000 real listings from certified traders. The trained ensemble is compiled into a **pure-Python module** (`model_formula.py`, 38.4 MB) that evaluates all trees using only `math` — zero heavy dependencies at runtime.

---

## 2. Project Goals

1. **Accurate riven pricing** — give users a reliable second opinion on riven value
2. **Zero-dependency inference** — bot and CLI must work anywhere Python works, without xgboost/numpy/pandas
3. **Live trash floor** — bottom-end prices fetched from warframe.market API (online-only sellers), not hardcoded
4. **OCR data collection** — user-submitted corrections from screenshot OCR build a labeled dataset for future model improvements
5. **WFM cross-reference** — `/price wfm` lets users compare model prediction against a live auction listing

---

## 3. Directory Layout

```
riven pc/
├── .env                          # DISCORD_TOKEN=... (gitignored, never commit)
├── requirements.txt              # Full deps (inference only needs stdlib + requests)
├── README.md                     # User-facing: setup, CLI usage, bot commands
├── architecture.md               # System design, data flow diagrams, component map
├── logic.md                      # Algorithm details: features, grade formula, model params
├── info.md                       # ← THIS FILE: comprehensive agent onboarding
│
├── src/                          # ALL source code (run from this directory)
│   ├── bot.py                    # Discord bot — slash commands, context menu, embeds
│   ├── inference.py              # Prediction orchestrator — market rules → features → formula
│   ├── model_formula.py          # GENERATED — 1,544 trees as pure Python (38.4 MB)
│   ├── model_export.py           # XGBoost JSON → model_formula.py generator + validation
│   ├── features.py               # Feature engineering — grades, CSV tiers, neg weights, flags
│   ├── grading.py                # Stat value → grade percentage (dispo-aware, rank-normalized)
│   ├── pricing.py                # Data loading, stat name resolution, CSV parsing
│   ├── trash_cache.py            # warframe.market API trash price fetcher + 48h cache
│   ├── ocr.py                    # Screenshot OCR: preprocess → RapidOCR → parse → stats/rolls/MR
│   ├── collected_db.py           # SQLite schema + queries for user OCR submissions
│   ├── price_checker.py          # CLI entry point — argparse, formatting
│   ├── prepare_training_data.py  # Dual-DB → clean parquet pipeline
│   ├── train.py                  # XGBoost training + evaluation
│   └── build_market_stats.py     # Per-weapon market volume/ceiling from training data
│
└── data/                         # ALL data files (models, configs, source DBs, caches)
    ├── model.json                # Trained XGBoost model (loaded by model_export.py)
    ├── feature_config.json       # Feature list, category encodings, training metrics
    ├── training.parquet          # Clean combined training data (~76K rows)
    ├── features.parquet          # Feature matrix (32 columns)
    ├── test_backup.parquet       # 5% holdout from backup.db
    ├── test_marketbot.parquet    # 10% holdout from marketbot.db
    ├── trash_cache.json          # Weapon → {avg_price, listings, fetched_at} (48h TTL)
    ├── market_stats.json         # Weapon → {market_volume, price_ceiling}
    ├── dispo.json                # Weapon disposition values (0.50–1.55)
    ├── weapons.json              # Weapon catalogue: URL name, display name, type, incarnon flag, variants
    ├── stat_aliases.json         # Stat abbreviation → API name (e.g. "cc" → "critical_chance")
    ├── stat_weights.json         # Stat → {positive_weight, negative_weight (0-10), harmless (bool)}
    ├── Rolls & Resources - Rolls(1).csv  # Community guide: per-weapon best stats, tiers
    ├── backup.db                 # Source DB — forum riven listings (~6.5M rows)
    ├── marketbot.db              # Source DB — live buyout scans
    ├── user_collected.db         # User OCR submissions + price check logs
    ├── allowed_users.json        # Discord user ID whitelist for bot commands
    ├── weapon_popularity.json    # Per-weapon rolled riven counts (all weapons, >50 threshold)
    ├── blacklist.txt             # Trusted trader names for backup.db (2,472 names)
    └── blackList(1).txt          # Trusted trader names for marketbot.db (2,350 names)
```

---

## 4. Module Reference

### 4.1 Runtime Modules (used by bot/CLI)

#### `bot.py` — Discord Bot
- **Size**: ~800 lines
- **Dependencies**: discord.py, requests, inference, ocr, collected_db, trash_cache
- **Entry point**: Run with `python bot.py` from `src/`
- **Authorization**: All commands + context menu gated behind `data/allowed_users.json` whitelist. Unauthorized users get silent ephemeral "Not authorized." response.
- **Command group**: `price = app_commands.Group(name="price")`
  - `/price weapon stats [invisible]` — text-based prediction
  - `/price image <attachment> [url] [invisible]` — OCR screenshot or image URL
  - `/price wfm <link> [invisible]` — WFM auction cross-reference
- **Standalone**: `/stats [invisible]` — model metrics
- **Context menu**: "Beta Test Price" — right-click message with riven screenshot
- **Key design**: All blocking calls (OCR, prediction, WFM API, image download) run in `ThreadPoolExecutor(max_workers=2)` to not block the Discord event loop
- **Ephemeral**: All commands default `invisible=True` (response only visible to caller)
- **Embeds**: `_build_beta_price_embed()` for OCR results, `_build_wfm_price_embed()` for WFM comparison (side-by-side: model vs listed, color-coded delta)
- **Price check logging**: Every `/price image`, `/price wfm`, and `Beta Test Price` invocation logged to `user_collected.db` via `insert_price_check()` — stores weapon, stats, predicted price, pricing path, and (for wfm) listed price + seller. Silent on failure.

#### `inference.py` — Price Predictor
- **Size**: ~310 lines
- **Dependencies**: features, trash_cache, grading, model_formula (or xgboost as fallback)
- **Class**: `PricePredictor` — singleton, loads formula at init
- **Key function**: `predict_price(weapon, pos_entries, neg_entry, rolls, rank)` → `{price, log_price, confidence_low, confidence_high, via}`
- **Market rules** (applied BEFORE model):
  - No negative (2p0n/3p0n) → trash floor only
  - 2p1n on non-viable weapon → trash floor only
  - 2p1n on viable weapon → model with trash floor lower bound
  - Hard kill neg (weight ≥10, no weapon exception) → trash floor only
  - 3p1n → model, then grade-adjusted, then max vs trash floor
- **Grade multiplier** (`_compute_grade_multiplier`): post-model adjustment based on grade thresholds — triple-A (×1.30), quad-A (×1.50), C- penalties (×0.82 per bad positive, ×0.90 for bad negative). Dead stats (positive_weight=0) excluded.
- **True hard kill**: `is_hard_kill_neg()` in features.py checks stat_weights.json dynamically — any negative with weight ≥10 kills unless weapon has exception. Current exceptions: Felarx/Phenmor/Laetum (-cc), Magistar/Ogris (-sd).
- **Viable 2p1n weapons**: ~40 weapons where median 2p1n price > 500p in training data (hardcoded set)
- **Fallback**: If `model_formula.py` import fails, falls back to xgboost with `model.json`
- **Trash floor**: `trash_cache.get_trash_floor(weapon)` → cheapest 3 online listings average + stat bonus

#### `model_formula.py` — Pure-Python XGBoost
- **Size**: 38.4 MB (GENERATED — do not edit by hand)
- **Generated by**: `model_export.py`
- **Constants**: `FEATURE_ORDER` (32 feature names), `NUMERIC_FEATURES` (29 names), `BASE_SCORE` (6.933217), `LOG_RMSE` (0.7159)
- **Trees**: List of 1,544 trees. Each tree is a flat list of nodes (index = node ID).
  - Leaf: `[-1, value]`
  - Numeric split: `[feat_idx, threshold, yes_child, no_child]` → go yes if `val < threshold`
  - Numeric split w/ custom missing: `[feat_idx, threshold, yes_child, no_child, missing_child]`
  - Categorical split: `[feat_idx, (code1,code2,...), yes_child, no_child]` → go yes if `int(val) in tuple`
- **Function**: `predict_log_price(feature_vector)` → returns `BASE_SCORE + sum(leaf_values)`
- **Usage**: `price = math.expm1(predict_log_price(vec))`

#### `features.py` — Feature Engineering
- **Size**: ~560 lines
- **Dependencies**: grading, pricing
- **Key function**: `engineer_features(weapon, pos_entries, neg_entry, rolls, rank)` → dict of 32 feature values
- **Also provides**: `get_stat_bonus(weapon, pos_entries)` → 0, 50, or 100 based on CSV tier matches
- **Negative weight features** — the most complex part:
  - Loads `stat_weights.json` (URL-encoded stat names as keys)
  - `neg_weight`: 0-10 from stat_weights
  - `neg_kills_riven`: weight ≥9 AND neg NOT in CSV best-neg tier AND NOT a weapon exception
  - `neg_good_for_weapon`: neg IS in CSV best-neg tier
  - `neg_impact`: `neg_weight` × `pos_count_in_csv` interaction term
  - Weapon exceptions: Felarx/Phenmor/Laetum ignore `-critical_chance` (0% base CC)
  - `neg_is_harmless`: from stat_weights `harmless` flag
- **Data files loaded** (lazy, cached): dispo.json, weapons.json, stat_weights.json, market_stats.json, Rolls CSV
- **Training vs inference**: `build_features(df)` for batch training, `engineer_features(...)` for single inference — both must stay in sync

#### `grading.py` — Grade Calculator
- **Size**: ~310 lines
- **Class**: `GradeCalculator` — loads dispo.json at init
- **Grades normalize stats** across all weapons and dispositions:
  ```
  normalized = raw_value × 9.0 / (rank + 1)    # for rank != 8
  expected = base_value × disposition × bonus_malus
  grade_pct = (|normalized| / expected - 1.0) × 100   # positives
  grade_pct = (1.0 - |normalized| / expected) × 100   # negatives
  ```
- **Grade letters**: S (≥ 9.5%), A+ (7.5-9.5%), A (5.5-7.5%), A- (3.5-5.5%), B+ (1.5-3.5%), B (-1.5 to 1.5%), B- (-3.5 to -1.5%), C+ (-5.5 to -3.5%), C (-7.5 to -5.5%), C- (-9.5 to -7.5%), F (< -9.5%)
- **Bonus/malus multipliers** vary by pattern (2p1n pos: 1.2375, neg: -0.495; 3p1n pos: 0.9375, neg: -0.75)

#### `trash_cache.py` — Trash Price Cache
- **Size**: ~175 lines
- **Dependencies**: requests
- **Key function**: `get_trash_floor(weapon)` → `(avg_price, listing_count)`
- **How it works**:
  1. Check `data/trash_cache.json` — if weapon entry exists and < 48h old, return cached
  2. If stale or missing, fetch from `https://api.warframe.market/v1/items/{weapon}/orders?include=item`
  3. Filter to sell orders with `ingame_name` present (online/in-game players only), `order_type = "sell"`
  4. Sort by price ascending, take cheapest 3, average them
  5. Cache result with timestamp, write back to JSON
  6. Rate limited: 6 seconds between API calls
- **Fallback chain**: fresh cache → stale cache (past 48h) → API fetch → hardcoded default per weapon type
- **Weapon URL name lookup**: Uses `weapons.json` to find the correct warframe.market URL name from any weapon identifier

#### `pricing.py` — Data Loading & Stat Resolution
- **Size**: ~267 lines
- **Key function**: `resolve_stats(args, weapon_data)` — parses CLI/bot stat strings into `{api_name, value}` entries
- **Loads**: weapons.json, stat_aliases.json, Rolls CSV
- **Stat matching**: Tries direct abbreviation match, then substring match, then alias chain

#### `ocr.py` — Riven Screenshot OCR
- **Size**: ~1,436 lines
- **Dependencies**: PIL (Pillow), cv2 (OpenCV), numpy, rapidocr (ONNX), easyocr (fallback)
- **Key function**: `process_riven_image(image_bytes)` → `{weapon, positives[], negative, rolls, mr, needs_review, review_reasons, confidence}`
- **Pipeline**:
  1. Preprocess: grayscale → bilateral filter → adaptive Gaussian threshold → upscale to ~800px height
  2. OCR: RapidOCR (primary) or EasyOCR (fallback)
  3. Parse: 4 regex tiers for stat matching, weapon name fuzzy matching, roll/MR extraction
  4. Post-process: missing decimal fix, leading-digit strip, max-3-positives reclassification, overlapping line dedup, stat name resolution
  5. Secondary scan: bottom 20% crop for roll counter (if not found in main pass)
- **Review flags**: weapon not found, < 2 positives, no negative, all values < 10%, unresolved stat names, implausible values (> 500%), low OCR confidence
- **Known accuracy**: ~80-90% on Discord-resolution screenshots. Sign detection and decimal preservation are the main failure modes.

#### `collected_db.py` — User Submission Database
- **Size**: ~210 lines
- **Database**: `data/user_collected.db` (SQLite, auto-created)
- **Tables**:
  - `submissions` — weapon, stats (JSON), rolls, mr, user_valuation, image_url, ocr_confidence, needs_review, created_at
  - `price_checks` — source, weapon, pos1-3 name/val, neg name/val, rolls, rank, predicted_price, confidence_low, confidence_high, via, wfm_listed_price, wfm_seller, created_at
- **Key functions**: `insert_submission()`, `get_submissions()`, `get_user_stats()`, `insert_price_check()`

### 4.2 Training Modules (offline only)

#### `prepare_training_data.py` — Data Pipeline
- **Size**: ~346 lines
- **Dependencies**: pandas, numpy, sqlite3
- **Dual-source pipeline**:
  1. Load `blacklist.txt` (2,472 names) + `blackList(1).txt` (2,350 names)
  2. Load backup.db — filter to trusted traders, price 5-100,000, parse stat columns directly
  3. Load marketbot.db — filter to trusted traders, parse `attributes_json` (list of `{positive, url_name, value}` dicts) into flat columns, price 2,000-100,000
  4. Remove flex/meme prices on both: `is_flex_price()` checks prices >50k for repeating digits, known meme numbers, 5-digit all-same-digit patterns
  5. Per-weapon IQR outlier removal (within [Q1-1.5×IQR, Q3+1.5×IQR])
  6. Hold out 5% (backup) + 10% (marketbot) as test parquet files
  7. Add derived columns: pos_count, has_neg, pattern, is_unrolled, days_since_post
  8. Save training.parquet, test_backup.parquet, test_marketbot.parquet
- **Flex detection**: `_FLEX_PRICES = {66666, 69696, 77777, 80085, 88888, 99999, 11111, 22222, 33333, 44444, 55555, 100000, 69420, 42069}` + any 5-digit all-same-digit
- **Marketbot defaults**: `rollCount=0`, `rank=8` (marketbot.db doesn't have these fields)

#### `train.py` — XGBoost Training
- **Size**: ~252 lines
- **Dependencies**: xgboost, numpy, pandas, sklearn
- **Loads**: `data/features.parquet`
- **Target**: `log1p(price)`
- **Params**: objective=reg:squarederror, lr=0.05, max_depth=8, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=10.0
- **Early stopping**: 50 rounds, up to 3,000 total
- **Outputs**: `data/model.json` + `data/feature_config.json` (includes category_mappings for inference-time encoding)
- **Feature ordering**: 29 numeric + 3 categorical (weapon_type, pattern, weapon)

#### `model_export.py` — Formula Generator
- **Size**: ~380 lines
- **Dependencies**: xgboost, numpy
- **Loads**: `data/model.json`, `data/feature_config.json`
- **Process**:
  1. Load XGBoost model, extract base_score from config
  2. Dump all 1,544 trees as JSON
  3. Flatten each tree: walk nested JSON, build list where index=nodeid
  4. Encode nodes compactly — categorical thresholds as sorted tuples
  5. Generate `model_formula.py` with embedded TREES list
  6. Validate: random test vectors → compare formula output vs direct JSON tree walk (must match < 1e-8) and vs xgb.predict() (informational, ~0.01-0.03 discrepancy expected)

#### `build_market_stats.py` — Market Statistics
- **Size**: ~65 lines
- **Dependencies**: pandas, numpy
- **Loads**: `data/training.parquet`
- **Computes per-weapon**: `market_volume` (log1p of listing count), `price_ceiling` (p95/p50 ratio)
- **Outputs**: `data/market_stats.json`
- **Defaults**: volume=4.0, ceiling=5.0 for weapons not in training data

---

## 5. Data Flow (End-to-End)

### Text Prediction
```
User input → pricing.resolve_stats() → inference.predict_price()
  → features.engineer_features() → model_formula.predict_log_price()
  → expm1() → max(model_price, trash_floor) → {price, low, high, via}
```

### Image Prediction (/price image + context menu)
```
Discord attachment → bytes → ThreadPoolExecutor:
  → ocr.process_riven_image() → {weapon, positives, negative, rolls, mr}
  → inference.predict_price() → {price, ...}
→ _build_beta_price_embed() → Discord embed
```

### WFM Cross-Reference
```
WFM auction URL → regex extract auction ID → ThreadPoolExecutor:
  → GET /v1/auctions/entry/{id} → parse attributes from JSON
  → inference.predict_price() → {price, ...}
→ _build_wfm_price_embed() → side-by-side comparison embed
```

### Training
```
backup.db + marketbot.db
  → prepare_training_data.py (filter, clean, flex-check, holdout) → training.parquet
  → features.build_features() (grade, CSV, neg weight, flags, market stats) → features.parquet
  → train.py (XGBoost, early stopping) → model.json + feature_config.json
  → model_export.py (parse, flatten, generate, validate) → model_formula.py
```

---

## 6. Key Design Decisions (Why Things Are The Way They Are)

### Pure-Python formula (not xgboost at runtime)
The bot runs on whatever machine hosts it — installing xgboost/numpy/pandas is not always possible. The model is just arithmetic (1,544 depth-8 trees), so we compile it to pure Python. Tradeoff: 38.4 MB file, ~13-16 MB RAM for the tree structures.

### Market rules before model
The model was trained on 73% 3p1n listings. It never learned that 2p0n rivens are worthless. Hard rules catch these cases before the model hallucinates.

### Trash floor from live API (not hardcoded)
Trash prices vary wildly: Vulkar ~10p, Torid ~370p. Hardcoded values go stale. The API fetches real current listings from online sellers and caches for 48h. Falls back to stale cache rather than hardcoding.

### Negative weight features
The single biggest model improvement after flex filtering. The model didn't understand that -cc on a Phenmor is irrelevant (0% base CC) while -cd on a Torid is catastrophic. Five engineered features encode this domain knowledge.

### Dual-source training
backup.db has volume (forum listings over time); marketbot.db has high-end coverage (live buyout scans). Using both gives range. Marketbot is filtered to ≥2,000p to focus on its strength (high-end signal).

### Flex/meme price filter
Sellers post joke prices (69,420, 80,085, all 5s/6s/7s/8s/9s). Training on these taught the model that 69,420p is a valid price. Filtering them doubled high-end R².

### Stat bonus on trash floor
Even a "trash" riven with good stats is worth more than one with bad stats. The community CSV guide tells us which stats are desirable per weapon. +0/+50/+150/+300 bonus based on how many positives match.

### Grade-based price multiplier
Grades C+ through A don't move prices — only extremes matter. Triple-A (3+ live positives all ≥ A-) boosts ×1.30. Quad-A (including A- negative) boosts ×1.50. C- or worse positives penalize ×0.82 each. C- or worse negative penalizes ×0.90. Applied post-model, pre-floor. Dead stats (positive_weight=0) excluded from grade calculations.

### Dead stat filtering
Stats with `positive_weight: 0` in `stat_weights.json` (e.g. status duration, zoom, IPS damage) are invisible to the grade multiplier. A Torid with CC/MS/SD/-Zoom at AAAA grades should not price as a god roll — SD is useless on beam weapons. Filtering dead stats ensures only meaningful grades drive the multiplier.

### User whitelist
All Discord bot commands and context menu actions are gated behind `data/allowed_users.json`. Unauthorized users get a silent ephemeral "Not authorized." response. The whitelist is read from disk at check time (no caching) so changes take effect without restart.

### Price check logging
Every `/price image`, `/price wfm`, and `Beta Test Price` invocation is logged to the `price_checks` table with weapon, stats, predicted price, pricing path, and WFM comparison data (if applicable). Fire-and-forget with silent error suppression — logging failures never surface to users.

### OCR in thread pool (not async)
OCR and prediction are CPU-bound and make blocking HTTP calls. Discord.py's event loop must not block. `ThreadPoolExecutor(max_workers=2)` handles all heavy work.

---

## 7. Common Pitfalls & Gotchas

### Running from wrong directory
**Everything must run from `src/`**. Imports are flat (`from features import ...`, not `from src.features import ...`). The bot's `python bot.py` must be executed inside `src/`.

### model_formula.py is generated
Never edit it by hand. If the model changes, run `python src/model_export.py` to regenerate. If something is wrong with predictions, fix the training pipeline, not the formula.

### feature_config.json must match model_formula.py
The feature order, category mappings, and numeric/categorical split must be identical between training (feature_config.json), formula generation (model_export.py), and inference (inference.py). If you add/remove/reorder features, update all three.

### features.py has two code paths
`build_features(df)` for batch training and `engineer_features(...)` for single inference. They must produce identical features. If you change one, change the other.

### stat_weights.json keys are URL-encoded
Keys look like `base_damage_%2F_melee_damage` (URL-encoded `/`). `_get_stat_weights()` decodes them on load. Stat name matching must account for this.

### Windows encoding issues
Greek characters in paths, Unicode in prints. Use `python -X utf8` flag or set `PYTHONUTF8=1`. The bot runs fine since it doesn't print to terminal.

### Warframe.market API rate limit
10 requests per minute. `trash_cache.py` enforces 6-second delay. Don't bypass this — you'll get IP-banned.

### Marketbot data is sparse
marketbot.db only has `owner_name`, `weapon_url_name`, `buyout_price`, `starting_price`, `attributes_json`, `first_seen_at`. No roll count, no rank. We default to `rollCount=0, rank=8`.

### OCR needs the image bytes, not a URL
Discord attachments expire. Download the bytes immediately when the interaction is received, pass them to the thread pool.

---

## 8. Adding a New Feature

1. **Add to `features.py`**: Both in `engineer_features()` (single inference) and `build_features()` (batch training). Use the same logic.
2. **Add to `train.py` `NUMERIC_FEATURES`** list (or `CATEGORICAL_FEATURES` if categorical).
3. **Retrain**: `prepare_training_data.py` → `features.py` → `train.py` → `model_export.py`
4. **Update `model_export.py`** validation section: add the new feature to the random test vector generator so it's covered by formula validation.
5. **Update `inference.py`**: If it's a numeric feature, it's automatically included via the feature_order list. If it's categorical, add encoding logic to `_build_formula_vector()` and `_build_feature_vector()`.
6. **Update docs**: feature_config.json is auto-generated, but update the feature tables in logic.md and this file.

---

## 9. Retraining Checklist

```bash
cd src

# Step 1: Prepare data
python -X utf8 ../prepare_training_data.py
# Expected: ~76K training rows, test parquet files created
# Check: training.parquet, test_backup.parquet, test_marketbot.parquet exist

# Step 2: Engineer features
python -X utf8 ../features.py
# Expected: features.parquet with 32 feature columns
# Check: features.parquet row count matches training.parquet

# Step 3: Train model
python -X utf8 ../train.py
# Expected: R² ~0.64, model.json + feature_config.json saved
# Check: feature_config.json has updated metrics and category_mappings

# Step 4: Export formula
python -X utf8 ../model_export.py
# Expected: "All tests passed — formula matches JSON tree dump exactly."
# Check: model_formula.py regenerated, imports cleanly

# Step 5: Rebuild market stats (if retraining changed the data)
python -X utf8 ../build_market_stats.py
# Check: market_stats.json updated

# Step 6: Sanity check inference
python -c "
from inference import predict_price
from pricing import resolve_stats, find_weapon
w = find_weapon('torid')
pos, neg = resolve_stats(['cc=187.5', 'cd=120', 'ms=80', '-zoom=45'], w)
r = predict_price(w['url_name'], pos, neg, rolls=5)
print(f'Torid cc/cd/ms -zoom: {r[\"price\"]:,}p (range: {r[\"confidence_low\"]:,} - {r[\"confidence_high\"]:,})')
"
```

---

## 10. Discord Bot Deployment

```bash
cd src
python bot.py
```

**Requirements**: `.env` file at project root with `DISCORD_TOKEN=...`

**What happens on startup**:
1. OCR model pre-loaded (RapidOCR)
2. Pricing model pre-loaded (model_formula.py or xgboost fallback)
3. Slash commands synced to Discord
4. Prints "Logged in as {bot.user}"

**Bot needs these intents**: message_content, guild_messages

**The bot will crash if**: DISCORD_TOKEN is missing, model files are missing, OCR engine fails to load (non-fatal, prints warning)

---

## 11. External Services

| Service | Endpoint | Rate Limit | Used By |
|---|---|---|---|
| warframe.market API (orders) | `/v1/items/{weapon}/orders` | 10/min | trash_cache.py |
| warframe.market API (auctions) | `/v1/auctions/entry/{id}` | 10/min | bot.py (/price wfm) |
| Discord API | Gateway + REST | Per-bot limits | bot.py |
| Discord CDN | `cdn.discordapp.com` | None | bot.py (image download) |

---

## 12. Version History

| Date | Change |
|---|---|
| 2026-08-09 | Grade-based price multiplier (triple-A/quad-A boost, C- penalty), dead stat filtering, user ID whitelist (allowed_users.json), price check logging (price_checks table), weapon popularity data (weapon_popularity.json), stat bonus rescaled to 0/50/150/300, hard kill neg rule (weight ≥10) |
| 2026-07-20 | Current state: 1,544 trees, 32 features (29+3), dual-DB training, flex filter, neg weight features, /price image, /price wfm, invisible param |
| Pre-2026-07 | Initial: 1,570 trees, 24 features (21+3), backup.db only, no flex filter, no neg weights |

---

## 13. Quick Reference for Common Tasks

**"The model is underpricing god rolls on weapon X"**
→ Weapon X likely has low market_volume (niche) and the model doesn't capture collector premium. Could add a "scarcity" feature or increase price_ceiling weight. Check `market_stats.json` for X's volume and ceiling.

**"The OCR keeps misreading stat Y"**
→ Add a variant to `STAT_NAME_ALIASES` in ocr.py, or add a post-processing rule. Check if RapidOCR is consistently misreading specific glyphs.

**"Trash prices seem wrong"**
→ Check `data/trash_cache.json` — are the timestamps recent? Is the cache stale? Run `python src/trash_cache.py` to force-refresh. Check if the weapon URL name is correct.

**"Add a new weapon to the viable 2p1n list"**
→ Edit `_2P1N_VIABLE_WEAPONS` set in `inference.py`. Only add if median 2p1n price is verifiably >500p in current market data.

**"The bot is slow to respond"**
→ Prediction itself is fast (< 50ms for 1,544 trees). The bottleneck is usually: OCR (200-500ms), WFM API (network latency), or trash cache API calls on cache miss (6s rate limit delay). Check which step is slow first.

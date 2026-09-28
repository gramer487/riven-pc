# Riven Pricing Algorithm (ML-Based)

> ⚠️ **Branch note (2026-09):** on the `appraisal` branch the pricing model is **retired** — the bot now grades rivens from screenshots and sims DPS against underframe.site community builds (`/appraise`, `/gradeimage`). See [architecture.md](architecture.md) and [info.md](info.md) for the current system. This document describes the pricing algorithm, which is unchanged on the `main` branch; the modules still exist in `src/` but are no longer wired into the bot.

Pricing is determined by an XGBoost regression model (1,544 trees, max_depth=8) trained on ~76,000 listings from two databases (backup.db forum listings + marketbot.db live buyouts) cross-referenced against 4,800+ certified traders across both sources. The model is extracted into a **pure-Python formula** with zero dependencies — no xgboost, numpy, or pandas needed at runtime.

## Architecture

```
backup.db (forum listings)     marketbot.db (live buyouts)
         ↓                              ↓
prepare_training_data.py
    │  filter by trusted traders (separate allowlists)
    │  filter flex/meme prices >50k (repeating digits, meme numbers)
    │  marketbot: only listings ≥2,000p
    │  per-weapon IQR outlier removal
    │  5% backup + 10% marketbot holdout
    ▼
~76K clean training rows
    │
    ▼
features.py: engineer_features()
    │  29 numeric + 3 categorical = 32 features
    ▼
data/features.parquet
    │
    ▼
train.py: XGBoost reg:squarederror on log1p(price)
    │  1,544 trees, max_depth=8, early stopping
    ▼
model.json + feature_config.json
    │
    ▼
model_export.py: extract → validate → generate
    │
    ▼
model_formula.py (38.4 MB, stdlib only)
    │
    ▼
inference.py (no xgboost, no numpy, no pandas)
    │
    ▼
Price prediction + confidence interval
```

## Model Formula

The XGBoost ensemble is extracted into a dependency-free Python module ([src/model_formula.py](src/model_formula.py)):

```
log1p(price) = base_score + sum(leaf_values across all trees)
price = expm1(log1p(price))
```

- **base_score**: 6.933 (mean of log1p(price) in training data)
- **Trees**: 1,544 (best iteration, early stopping at 50 rounds)
- **Leaf values**: Already incorporate the learning rate (eta=0.05) — no scaling needed
- **Validation**: Formula matches XGBoost JSON dump exactly (max diff < 1e-8). Remaining discrepancy vs `xgb.predict()` is ~1-3% at price level — within model RMSE.

Extraction is handled by [src/model_export.py](src/model_export.py), which parses the XGBoost JSON dump into compact flat node lists and generates the formula module. Re-run after retraining:
```bash
python src/model_export.py
```

## Model Performance

| Metric | Value |
|---|---|
| R² | 0.645 |
| MAE | 1,034 platinum |
| RMSE | 3,627 platinum |
| RMSE (log) | 0.716 |
| Within ±10% | 26% |
| Within ±20% | 40.5% |
| Within ±50% | 68.2% |
| Train / Test | 60,934 / 15,234 |

## Market Rules

Before the model runs, pattern-based rules filter known-bad configurations. The trash floor for each weapon is fetched dynamically from the warframe.market API (cached 48h, online-only sellers), with a stat-based bonus applied on top.

| Pattern | Rule | Price |
|---|---|---|
| 2p0n, 3p0n | No negative = no market value regardless of stat quality | Trash floor + stat bonus |
| 2p1n | Only ~40 weapons support 2p1n (weapons where median 2p1n price > 500p in training data) | Trash floor + stat bonus if unsupported, model if supported |
| 3p1n (hard kill neg) | Any negative with weight ≥10 in stat_weights.json AND not a weapon exception (e.g. Felarx -cc) forces trash floor regardless of positive quality | Trash floor + stat bonus |
| 3p1n (standard) | Standard riven format — routed to model, then grade-adjusted, with trash floor as lower bound | max(model × grade_mult, trash_floor + stat_bonus) |

### Trash Floor + Stat Bonus

The trash floor is weapon-specific and live (not hardcoded):

1. **Trash floor**: Cheapest 3 online/ingame listings for the weapon from warframe.market API, averaged — cached for 48h in [data/trash_cache.json](data/trash_cache.json). Rate-limited to 1 request per 6 seconds. Falls back to cached stale data before giving up. Only online/in-game players are counted.
2. **Stat bonus**: +0 if no positive stats match the weapon's CSV Best/Second tier, +50 for 1 match, +150 for 2 matches, +300 for 3 matches.

This means even bad rivens get a reasonable floor: `api_trash_price + stat_bonus`.

## Features (32 total: 29 numeric + 3 categorical)

### Stat Quality Features (7)
| # | Feature | Source | Description |
|---|---|---|---|
| 1 | `pos1_grade_pct` | grading.py | Grade % for best positive stat |
| 2 | `pos2_grade_pct` | grading.py | Grade % for second positive stat |
| 3 | `pos3_grade_pct` | grading.py | Grade % for third positive stat (NaN if 2-pos) |
| 4 | `neg_grade_pct` | grading.py | Grade % for negative stat (NaN if no neg) |
| 5 | `pos_grade_sum` | Derived | Sum of all positive grade percentages |
| 6 | `best_pos_grade` | Derived | Highest individual positive grade % |
| 7 | `worst_pos_grade` | Derived | Lowest individual positive grade % |

### Structural Features (5)
| # | Feature | Source | Description |
|---|---|---|---|
| 8 | `n_pos` | Derived | Number of positive stats (2 or 3) |
| 9 | `is_unrolled` | DB column | roll_count == 0 |
| 10 | `has_neg` | Derived | Whether a negative stat is present |
| 11 | `days_since_post` | DB column | Days since listing was posted (NaN if unknown) |
| 12 | `s_pos_count` | Derived | Count of S-tier (≥ +9.5%) positives, only meaningful when triple_A |

### CSV Tier Alignment Features (5)
| # | Feature | Source | Description |
|---|---|---|---|
| 13 | `pos1_in_best_tier` | CSV | Pos 1 is in weapon's best positive tier |
| 14 | `pos2_in_best_tier` | CSV | Pos 2 is in weapon's best positive tier |
| 15 | `pos3_in_best_tier` | CSV | Pos 3 is in weapon's best positive tier |
| 16 | `neg_csv_tier` | CSV BestNegatives | Negative tier ranking (1=best, 99=not found) |
| 17 | `pos_count_in_csv` | CSV | How many positives appear in weapon's CSV tiers (0-3) |

### Negative Weight Features (5)
| # | Feature | Source | Description |
|---|---|---|---|
| 18 | `neg_weight` | stat_weights.json | Universal severity 0-10 (0=harmless, 9+=kill-stat) |
| 19 | `neg_kills_riven` | Derived | Neg weight ≥9 AND not a weapon exception AND not in CSV best-neg tier |
| 20 | `neg_good_for_weapon` | Derived | Neg IS in the weapon's CSV best negative tier |
| 21 | `neg_impact` | Derived | `neg_weight` scaled by pos_count_in_csv — a bad neg only matters when positives are worth protecting |
| 22 | `neg_is_harmless` | stat_weights.json | stat_weights `harmless` flag (Impact, Zoom, Finisher damage) |

### Weapon Context Features (7)
| # | Feature | Source | Description |
|---|---|---|---|
| 23 | `dispo` | dispo.json | Weapon disposition (0.50–1.55) |
| 24 | `is_incarnon` | weapons.json | Weapon has an incarnon adapter |
| 25 | `market_volume` | market_stats.json | log1p(listing count) — low = niche, high = saturated |
| 26 | `price_ceiling` | market_stats.json | p95/p50 ratio — high = exponential god-roll upside |
| 27 | `weapon_type` | dispo.json | Categorical: rifle, pistol, shotgun, melee, archgun |
| 28 | `pattern` | Derived | Categorical: 2p0n, 2p1n, 3p0n, 3p1n |
| 29 | `weapon` | DB column | Categorical: weapon identity (416 values) |

### Synergy Flags (3)
| # | Feature | Source | Description |
|---|---|---|---|
| 30 | `triple_A` | Derived | All 3 positives ≥ A- grade (3.5%) |
| 31 | `quad_A` | Derived | All 4 stats (3 pos + neg) ≥ A- |
| 32 | `is_collector_roll` | Derived | cc+cd+ms (guns) or cd+as+range (melee) with any neg |

**triple_A / quad_A** capture the "all stats are good" synergy premium. Cross-checked against training data: triple_A adds ~+0.14 log units, quad_A adds ~+0.22 log units. S-tier counting (`s_pos_count`) lets the model learn interactions with `is_unrolled` (high S-count on unrolled rivens is less meaningful than on rolled ones).

**is_collector_roll** flags the universal trinity: cc + cd + ms for guns (or cd + attack_speed + range for melee) with any negative. These fetch a 2.45x median premium (4,900p vs 2,000p for all 3p1n) regardless of weapon — second only to `pattern` in feature importance (gain: 40).

**Negative weight features** (18-22) were added after analysis showed the model didn't understand which negative stats kill a riven. `neg_kills_riven` (gain: 44) is the third most important feature overall. Weapon-specific exceptions prevent false positives: Felarx, Phenmor, and Laetum have 0% base crit chance, so `-critical_chance` doesn't kill them.

**Market structure** features (25-26) capture how a weapon's market behaves beyond individual stat quality. `price_ceiling` (p95/p50 ratio) measures how much premium rolls can diverge from median — niche weapons often have exponential upside (e.g. Quartakk: 25x ceiling) while saturated weapons are compressed (e.g. Glaive: 3.6x).

## Grade Formula

Grades are a key feature. They normalize stat values across all weapons and dispositions.

```
normalized_value = raw_value * 9.0 / (rank + 1)   # if rank != 8
expected = base_value * disposition * bonus_malus
grade_val = |normalized_value| / expected
grade_pct = (grade_val - 1.0) * 100               # positive stats
grade_pct = (1.0 - grade_val) * 100               # negative stats
```

### Bonus/Malus

| Pattern | Pos Multiplier | Neg Multiplier |
|---|---|---|
| 2+ 0- | 0.99 | — |
| 2+ 1- | 1.2375 | -0.495 |
| 3+ 0- | 0.75 | — |
| 3+ 1- | 0.9375 | -0.75 |

### Grade Letter Ranges

| Grade | Range | Grade | Range |
|---|---|---|---|
| S | ≥ +9.5% | B- | -3.5% to -1.5% |
| A+ | +7.5% to +9.5% | C+ | -5.5% to -3.5% |
| A | +5.5% to +7.5% | C | -7.5% to -5.5% |
| A- | +3.5% to +5.5% | C- | -9.5% to -7.5% |
| B+ | +1.5% to +3.5% | F | < -9.5% |
| B | -1.5% to +1.5% | | |

For negatives, the letter is inverted — a mild negative (close to 0) gets an S grade; a harsh negative gets an F.

### Grade-Based Price Multiplier

After the model predicts, a grade threshold multiplier adjusts the result. Middle grades (C+ through A) are neutral — they don't differentiate price. Only extremes matter.

| Condition | Multiplier | Effect |
|---|---|---|
| Mid grades (C+ through A) | ×1.00 | Flat — no grade effect |
| Triple A (3+ live positives ≥ A-) | ×1.30 | God-roll boost |
| Quad A (triple A + neg ≥ A-) | ×1.50 | Perfect roll premium |
| Each positive C- or worse | ×0.82 | Stacks (floors at ×0.40) |
| Negative C- or worse | ×0.90 | Milder than bad positive |

**Dead stats** (positive_weight=0 in stat_weights.json) are excluded from all grade multiplier calculations. They don't count toward triple-A and their bad grades don't penalize. This prevents an A-grade status_duration on Torid (a beam weapon where SD does nothing) from unlocking god-roll pricing. Only "live" stats — those with positive_weight > 0 — contribute to the multiplier.

## Training Data

### Sources

| Source | Type | Allowlist | Filter |
|---|---|---|---|
| `backup.db` | Forum listings (~6.5M rows) | `blacklist.txt` (2,472 names) | price 5-100,000, no flex/meme, IQR clean |
| `marketbot.db` | Live buyout scans | `blackList(1).txt` (2,350 names) | price 2,000-100,000, no flex/meme, IQR clean |

256 names appear in both allowlists.

### Flex/Meme Price Filter

Any listing strictly above 50,000 platinum is checked against known flex patterns:
- **Repeating digits**: 55555, 66666, 77777, 88888, 99999 (also any 5-digit all-same-digit)
- **Known meme numbers**: 69420, 80085, 42069, 69696
- **Round cap**: 100000

Prices above 100,000 are always dropped (hard cap). These filters removed ~160 contaminated listings and doubled high-end R² from 0.257 to 0.584.

### Holdout Strategy

- 5% random holdout from backup.db (test_backup.parquet)
- 10% random holdout from marketbot.db (test_marketbot.parquet)
- Separate holdouts preserve distribution characteristics of each source

### Output Files

- [data/training.parquet](data/training.parquet) — combined training data
- [data/features.parquet](data/features.parquet) — feature matrix for training
- [data/test_backup.parquet](data/test_backup.parquet) — 5% backup holdout
- [data/test_marketbot.parquet](data/test_marketbot.parquet) — 10% marketbot holdout

## OCR Pipeline

The Discord bot's context menu uses [src/ocr.py](src/ocr.py) to extract riven stats from screenshots. It handles low-res images (256×366+) typical of Discord embeds.

### Preprocessing

1. **Grayscale** — convert RGB screenshot to single channel
2. **Bilateral filter** (d=9, σ_color=75, σ_space=75) — denoise while preserving text edges
3. **Adaptive Gaussian threshold** (block=11, C=2) — separates light text from dark background without fixed cutoff
4. **Upscale** to ~800px height (INTER_CUBIC) — gives the OCR model enough pixel density for small text

The engine is **RapidOCR** (ONNX-based, PP-OCRv6 models) with EasyOCR as a graceful fallback. RapidOCR was chosen because it runs without PyTorch or a GPU.

### Stat Parsing — 4 Regex Tiers

OCR on low-res images is noisy: signs drop, decimals vanish, spaces fuse, glyphs misread. Four regex tiers attempt in order of specificity:

| Tier | Regex | Matches | Example |
|---|---|---|---|
| 1 | `SPACE_DECIMAL_RE` | Number with space as decimal | `"+2 5 Range"` → +2.5 range |
| 2 | `FACTION_DAMAGE_RE` | Faction multiplier format | `"x0.58 Damage to Infested"` → -42% |
| 3 | `STAT_LINE_RE` | Standard stat with optional sign | `"+187.5% Critical Damage"` |
| 4 | `NOSIGN_STAT_RE` | Stat with dropped sign | `"107.1% Impact"` (sign unknown) |

**Tier 2 (faction damage)** converts the multiplier to a percentage penalty: `(value - 1.0) × 100%`. E.g. `x0.58` → `-42%`. Faction damage is always negative.

### Post-Processing Rules

OCR introduces systematic errors that are correctable with domain knowledge:

1. **Missing decimal fix**: `1071%` → `107.1%` — if value > 500, is an integer, and has `%`, divide by 10. (No riven stat ever legitimately exceeds 500%.)

2. **Leading-digit strip**: `43.2% PunchThrough` → `3.2%` — OCR sometimes reads `+` as digit `4`. When no explicit sign exists and dropping the first digit produces a plausible value (< 500), use it.

3. **Max-3-positives reclassification**: A riven can have at most 3 positive stats. If more are found, stats without an explicit `+` sign get reclassified as the negative (bottom-up). This catches negative signs dropped by OCR.

4. **Overlapping line dedup**: Lines within 12px y-distance of each other are merged — OCR sometimes reads the same stat line as two separate blocks.

5. **Stat name resolution**: OCR text is matched against `STAT_NAME_ALIASES` (display names like "Damage to Infested" → API name `damage_vs_infested`), then the abbrev map from `stat_aliases.json`. Fused-word variants (e.g. "punchthrough" → `punch_through`, "damagetoinfested" → `damage_vs_infested`) are handled explicitly.

### Roll Counter Detection

The roll counter ("Rolls: 14") is often in much smaller font (10-15px) than stat text and gets missed by the main OCR pass. A second-pass scan of the bottom 20% of the image is run when rolls weren't found:

1. Crop bottom region at 80%, 85%, and 88% of image height (position varies)
2. For each crop, try both normal Otsu threshold and inverted (text can be light or dark)
3. Upscale 5×, run OCR
4. Match `ROLL_RE` patterns first, then standalone numbers (filtering out letter-containing text to skip MR labels)

### Review Flags

The parser sets `needs_review=True` when any of these occur:
- Weapon not detected or fuzzy match only
- Fewer than 2 positive stats
- No negative stat detected
- All positive values < 10% (probable OCR misread)
- Unresolved stat names (no API mapping found)
- Implausible stat values (> 500%)
- OCR confidence < 50%

These flags turn the Discord embed orange and add a "⚠️ Needs Review" section, prompting the user to verify before submitting their valuation.

## Known Limitations

1. **Weapon popularity blind spot**: The model doesn't fully know which weapons are meta/popular. It can predict 24,000p for a Bo riven with cc/cd/fr when the real price is ~5,500p because Bo has little demand. Market volume partially addresses this but doesn't capture meta shifts. `data/weapon_popularity.json` (per-weapon rolled riven counts from all databases) is available as a reference but not yet wired into model features.

2. **Niche weapon upside**: Low-volume weapons (Quatz, Kuva Brakk) have inverted volume-price relationships — scarcity signals collector premium, not "cheap weapon." The model underprices god rolls on obscure weapons.

3. **No meta-awareness**: The model is frozen at training time. Weapon reworks, new incarnons, and meta shifts aren't reflected until retraining with fresh data.

4. **2p1n is weak**: Only ~40 weapons support 2-positive configurations. The model's 2p1n training data is sparse (11% of listings).

5. **OCR is ~80-90% accurate**: Sign detection, decimal preservation, and roll scanning all fail in predictable ways on low-res Discord embeds. User corrections are stored for future improvement.

## Files

| File | Purpose |
|---|---|
| `src/prepare_training_data.py` | Filter dual DBs by trusted traders, remove flex/meme prices, output parquet |
| `src/features.py` | Feature engineering (grades, CSV tiers, neg weights, weapon flags, stat bonus) |
| `src/train.py` | XGBoost training, evaluation, save model + config |
| `src/model_export.py` | Extract trained model → pure-Python model_formula.py |
| `src/build_market_stats.py` | Compute per-weapon market stats → data/market_stats.json |
| `src/model_formula.py` | Generated — 1,544 trees as flat Python lists, stdlib only (38.4 MB) |
| `src/inference.py` | Load formula, apply market rules, predict price (no heavy deps) |
| `src/grading.py` | GradeCalculator — stat value → grade percentage |
| `src/trash_cache.py` | Fetch + cache weapon trash prices from warframe.market API (online-only, 48h TTL) |
| `src/pricing.py` | Data loading, stat resolution, CSV parsing |
| `src/price_checker.py` | CLI entry point |
| `src/bot.py` | Discord bot: /price (text/image/wfm), context menu OCR, /stats |
| `src/ocr.py` | Riven screenshot OCR: preprocessing → RapidOCR → stat/roll/MR parsing |
| `src/collected_db.py` | SQLite DB for user OCR submissions + price check logging |

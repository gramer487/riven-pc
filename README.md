# Riven Price Checker

ML-based Riven mod price checker for Warframe. Takes a weapon name and stat values (or screenshot, or WFM auction link), predicts market price using an XGBoost model trained on ~76,000 listings from 4,800+ certified traders across two databases.

**Inference is pure Python** — the trained model is extracted into a dependency-free formula module. No xgboost, numpy, or pandas needed at runtime.

## Setup

```bash
pip install -r requirements.txt
```

For **inference only** (running the bot or CLI), only `requests` and `math` are needed beyond stdlib. The full `requirements.txt` is only required for retraining or OCR.

## CLI Usage

```bash
python src/price_checker.py <weapon> <stat1=value> <stat2=value> [stat3=value] [-neg=value] [rolls=N]

# Examples
python src/price_checker.py torid cc=187.5 cd=120.3 ms=90.0 -zoom=45 rolls=5
python src/price_checker.py okina cd=120.3 range=3.4 speed=69.3 -punc=93.2 rolls=3
python src/price_checker.py glaive cd=90 speed=45 range=2 -finisher=100 rolls=10
```

- Weapon name can be display name ("Kuva Bramma") or URL name ("torid")
- Stats use abbreviations: `cc` = crit chance, `cd` = crit damage, `ms` = multishot, etc.
- Values after `=` or `:` (e.g. `cd=120.3` or `cc:187.5`)
- Negative stat prefixed with `-` (e.g. `-zoom` or `-zoom=45`)
- `--json` for JSON output, `-v` for verbose

## Discord Bot

Set your bot token in `.env`:
```
DISCORD_TOKEN=your_token_here
```

**Run from the `src/` directory** (imports use flat paths):
```bash
cd src
python bot.py
```

### Slash Commands

#### `/price weapon stats [invisible]`
Predict price from weapon name + stat text (same syntax as CLI). Example: `torid cc=187.5 cd=120.3 ms=90.0 -zoom=45 rolls=5`

#### `/price image <attachment> [url] [invisible]`
Upload a riven screenshot (or paste an image URL) and get an OCR-extracted price prediction. The bot runs OCR to detect weapon, stats, rolls, and MR, then predicts the price. Ephemeral by default.

#### `/price wfm <link> [invisible]`
Paste a warframe.market auction link (e.g. `https://warframe.market/auction/69f27f1bc735ec0520ebb561`). The bot fetches the auction details via the WFM API, predicts the model price, and shows a side-by-side comparison with the listed price. The model prediction deliberately ignores the listed price — it's a second opinion. Ephemeral by default.

#### `/stats [invisible]`
Show model statistics (R², MAE, RMSE, within-% accuracy, training data size).

All commands accept an `invisible` parameter (default `True` = ephemeral response only you can see; `False` = visible to everyone).

### Context Menu: Beta Test Price

Right-click any message containing a riven screenshot → **Apps → Beta Test Price**. The bot:

1. Downloads the image attachment
2. Runs OCR ([src/ocr.py](src/ocr.py)) to extract weapon, stats, rolls, and MR
3. Predicts the price using the model
4. Shows an embed with detected results + price estimate (green = clean, orange = needs review)
5. User clicks **Submit Valuation** to open a modal and enter their price estimate
6. The submission is stored in `data/user_collected.db` for future model training

The OCR pipeline handles low-res screenshots (256×366+) from Discord. It detects sign errors, missing decimals, faction damage multipliers, and dropped signs — flagging ambiguous reads for manual review.

## How It Works

An XGBoost regression model (1,544 trees, 32 features) trained on ~76,000 listings from two databases:
- **backup.db**: Forum listings, filtered by `blacklist.txt` (2,472 certified traders), prices 5-100,000
- **marketbot.db**: Live buyout scans, filtered by `blackList(1).txt` (2,350 certified traders), prices 2,000-100,000

Flex/meme prices (repeating digits, known meme numbers above 50k) are filtered out. The trained ensemble is extracted into [src/model_formula.py](src/model_formula.py) — a pure-Python module that evaluates all trees using only `math` from stdlib.

**Market rules** frame the model:
- **Trash floor**: Fetched live from warframe.market API (cheapest online listings per weapon, cached 48h) + stat quality bonus (+0/+50/+150/+300)
- **2p0n / 3p0n** → trash floor only (no negative = no market value)
- **2p1n** → model only for ~40 viable weapons; others get trash floor
- **Hard kill negative** → any weight ≥10 negative (e.g. -cc, -cd, -dmg) forces trash floor unless the weapon has an exception
- **3p1n** → model prediction, then grade multiplier (triple-A/quad-A boosts, C- penalties), then max vs trash floor

**Negative weight features** identify kill-stats with weapon-specific exceptions (Felarx/Phenmor/Laetum -cc, Magistar/Ogris -sd). **Grade-based pricing** adjusts model output: triple-A (all 3 live positives ≥ A-) gets ×1.30, quad-A (including negative) gets ×1.50, while C- or worse stats penalize. Dead stats (positive_weight=0) are excluded from grade calculations.

See [architecture.md](architecture.md) for system design and [logic.md](logic.md) for detailed algorithm and model documentation. See [info.md](info.md) for a comprehensive project overview suitable for onboarding.

## Model Performance

| Metric | Value |
|---|---|
| R² | 0.645 |
| MAE | 1,034p |
| RMSE (log) | 0.716 |
| Within ±50% | 68.2% |

## Retraining

```bash
python src/prepare_training_data.py   # Dual DB → clean parquet + test sets
python src/features.py                # Feature engineering → data/features.parquet
python src/train.py                   # Train model → data/model.json
python src/model_export.py            # Extract formula → src/model_formula.py
```

Requires `data/backup.db`, `data/marketbot.db`, `data/blacklist.txt`, and `data/blackList(1).txt`. After retraining, step 4 regenerates the pure-Python formula.

## Project Structure

```
├── src/
│   ├── price_checker.py          # CLI entry point
│   ├── bot.py                    # Discord bot (/price image|wfm|text, context menu OCR, /stats)
│   ├── ocr.py                    # OCR pipeline (RapidOCR → parse stats/rolls/MR)
│   ├── collected_db.py           # SQLite DB for user-submitted OCR valuations
│   ├── inference.py              # Prediction (market rules + formula, zero heavy deps)
│   ├── model_formula.py          # Generated — pure-Python tree ensemble, 38.4 MB (stdlib only)
│   ├── model_export.py           # Extracts XGBoost → model_formula.py
│   ├── features.py               # Feature engineering (32 features) + stat bonus
│   ├── grading.py                # Stat grade calculator
│   ├── trash_cache.py            # warframe.market API trash price cache (online-only, 48h TTL)
│   ├── pricing.py                # Data loading & stat resolution
│   ├── prepare_training_data.py  # Dual DB → clean parquet (flex/meme filter, IQR clean, holdout)
│   ├── build_market_stats.py     # Compute per-weapon market stats
│   └── train.py                  # XGBoost training
├── data/
│   ├── model.json                # Trained XGBoost model
│   ├── feature_config.json       # Feature list + category mappings + metrics
│   ├── training.parquet          # Clean combined training data (~76K rows)
│   ├── features.parquet          # Feature matrix (32 features)
│   ├── test_backup.parquet       # 5% backup.db holdout
│   ├── test_marketbot.parquet    # 10% marketbot.db holdout
│   ├── trash_cache.json          # Weapon trash prices (48h TTL)
│   ├── market_stats.json         # Per-weapon market volume & ceiling
│   ├── dispo.json                # Weapon disposition values
│   ├── weapons.json              # Weapon catalogue (incarnon flags, types)
│   ├── stat_aliases.json         # Stat abbreviation → API name mapping
│   ├── stat_weights.json         # Universal stat weights (positive_weight, negative_weight, harmless)
│   ├── Rolls & Resources - Rolls(1).csv  # Community roll guide (best stats per weapon)
│   ├── backup.db                 # Source riven database — forum listings (~6.5M rows)
│   ├── marketbot.db              # Source riven database — live buyout scans
│   ├── user_collected.db         # User OCR submissions + price check logs
│   ├── blacklist.txt             # Trusted trader allowlist for backup.db (2,472 names)
│   ├── blackList(1).txt          # Trusted trader allowlist for marketbot.db (2,350 names)
│   ├── allowed_users.json        # Discord user ID whitelist
│   └── weapon_popularity.json    # Per-weapon rolled riven counts
├── info.md                       # Comprehensive project overview (agent onboarding)
├── logic.md                      # Algorithm & model documentation
├── architecture.md               # System design & data flow
└── requirements.txt
```

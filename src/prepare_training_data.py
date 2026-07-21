"""
Phase 1: Clean & prepare training data from backup.db + marketbot.db.

1. Cross-reference certified traders from respective blacklists
2. Parse marketbot.db JSON attributes into flat columns
3. Remove price outliers (per-weapon IQR, flex/joke prices)
4. Hold out 5% (backup) + 10% (marketbot) as test sets
5. Output clean parquet for feature engineering
"""

import json
import sqlite3
import time
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"

# ── Data sources ──
BACKUP_DB = DATA_DIR / "backup.db"
MARKETBOT_DB = DATA_DIR / "marketbot.db"
BLACKLIST_BACKUP = DATA_DIR / "blacklist.txt"
BLACKLIST_MARKETBOT = DATA_DIR / "blackList(1).txt"

# ── Outputs ──
OUTPUT_PATH = DATA_DIR / "training.parquet"
TEST_BACKUP_PATH = DATA_DIR / "test_backup.parquet"
TEST_MARKETBOT_PATH = DATA_DIR / "test_marketbot.parquet"

# ── Filters ──
MAX_PRICE = 100_000        # flex/joke prices above this are noise
MIN_PRICE = 5              # toss giveaway/list-error prices
MIN_PRICE_MARKETBOT = 2000 # only high-end data from marketbot
FLEX_THRESHOLD = 50_000    # prices strictly above this get flex-checked

# Known flex/meme prices (repeating digits, calculator words, cap)
_FLEX_PRICES = {66666, 69696, 77777, 80085, 88888, 99999, 11111, 22222, 33333, 44444, 55555, 100000, 69420, 42069}


def is_flex_price(price: float) -> bool:
    """Detect flex/meme listing prices that aren't real transactions."""
    p = int(price)
    if p <= FLEX_THRESHOLD:
        return False
    if p in _FLEX_PRICES:
        return True
    # Any 5-digit number that's all same digit (catches edge cases)
    s = str(p)
    if len(s) == 5 and len(set(s)) == 1:
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def load_names(path: Path) -> set:
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def parse_marketbot_attrs(attrs_json: str) -> dict:
    """Convert marketbot attributes_json to flat columns matching backup.db."""
    attrs = json.loads(attrs_json)
    result = {
        "pos1": None, "val1": None,
        "pos2": None, "val2": None,
        "pos3": None, "val3": None,
        "neg": None, "negVal": None,
    }
    pos_idx = 0
    for a in attrs:
        if a.get("positive"):
            pos_idx += 1
            if pos_idx <= 3:
                result[f"pos{pos_idx}"] = a.get("url_name", "")
                result[f"val{pos_idx}"] = a.get("value", 0)
        else:
            result["neg"] = a.get("url_name", "")
            result["negVal"] = abs(a.get("value", 0))
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Load
# ═══════════════════════════════════════════════════════════════════════════════

def load_backup(trusted: set) -> pd.DataFrame:
    """Load from backup.db, keeping only certified trader listings."""
    conn = sqlite3.connect(str(BACKUP_DB))
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS trusted (name TEXT PRIMARY KEY)")
    conn.executemany("INSERT OR IGNORE INTO trusted VALUES (?)", [(t,) for t in trusted])
    conn.commit()

    count = conn.execute(
        "SELECT COUNT(*) FROM rivens WHERE user IN (SELECT name FROM trusted)"
    ).fetchone()[0]
    print(f"  backup.db certified listings: {count:,}")

    df = pd.read_sql_query(
        """SELECT id, user, weapon, polarity, rollCount, rank, price, startPrice,
                  pos1, val1, pos2, val2, pos3, val3, neg, negVal, postDate
           FROM rivens
           WHERE user IN (SELECT name FROM trusted)
             AND price >= ? AND price <= ?""",
        conn, params=(MIN_PRICE, MAX_PRICE),
    )
    conn.close()

    # Remove flex/meme prices
    flex_mask = df["price"].apply(is_flex_price)
    flex_count = flex_mask.sum()
    if flex_count:
        print(f"  Dropped {flex_count:,} flex/meme prices >{FLEX_THRESHOLD:,}p")
        df = df[~flex_mask]

    print(f"  Loaded: {len(df):,} rows (filtered {MIN_PRICE}-{MAX_PRICE})")
    return df


def load_marketbot(trusted: set) -> pd.DataFrame:
    """Load from marketbot.db, converting JSON attributes to flat columns."""
    conn = sqlite3.connect(str(MARKETBOT_DB))
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS trusted (name TEXT PRIMARY KEY)")
    conn.executemany("INSERT OR IGNORE INTO trusted VALUES (?)", [(t,) for t in trusted])
    conn.commit()

    count = conn.execute(
        "SELECT COUNT(*) FROM seen_rivens WHERE owner_name IN (SELECT name FROM trusted)"
    ).fetchone()[0]
    print(f"  marketbot.db certified listings: {count:,}")

    rows = conn.execute(
        """SELECT owner_name, weapon_url_name, buyout_price, starting_price,
                  attributes_json, first_seen_at
           FROM seen_rivens
           WHERE owner_name IN (SELECT name FROM trusted)
             AND attributes_json IS NOT NULL""",
    ).fetchall()
    conn.close()

    records = []
    flex_count = 0
    for r in rows:
        owner, weapon, buyout, starting, attrs_json, first_seen = r
        price = buyout if buyout and buyout > 0 else (starting or 0)
        if price < MIN_PRICE_MARKETBOT or price > MAX_PRICE:
            continue
        if is_flex_price(price):
            flex_count += 1
            continue
        parsed = parse_marketbot_attrs(attrs_json)
        records.append({
            "id": f"mb_{len(records)}",
            "user": owner,
            "weapon": weapon,
            "polarity": None,
            "rollCount": 0,
            "rank": 8,
            "price": price,
            "startPrice": starting,
            "postDate": first_seen,
            **parsed,
        })
    market_df = pd.DataFrame(records)
    if flex_count:
        print(f"  Dropped {flex_count:,} flex/meme prices >{FLEX_THRESHOLD:,}p")
    print(f"  Loaded: {len(market_df):,} rows (filtered {MIN_PRICE_MARKETBOT}-{MAX_PRICE})")
    return market_df


# ═══════════════════════════════════════════════════════════════════════════════
# Clean
# ═══════════════════════════════════════════════════════════════════════════════

def clean_df(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Remove malformed rows and per-weapon IQR outliers."""
    initial = len(df)

    # Drop rows where ALL stat values are zero (malformed)
    val_cols = ["val1", "val2", "val3", "negVal"]
    all_zero = df[val_cols].fillna(0).eq(0).all(axis=1)
    df = df[~all_zero]
    print(f"  [{label}] Dropped {(initial - len(df)):,} malformed (all-zero)")

    # Per-weapon IQR outlier removal
    keep_mask = pd.Series(True, index=df.index)
    for weapon, group in df.groupby("weapon"):
        if len(group) < 5:
            continue  # too few to compute meaningful IQR
        q1 = group["price"].quantile(0.01)
        q3 = group["price"].quantile(0.99)
        iqr = q3 - q1
        lower = max(1, q1 - 1.5 * iqr)
        upper = q3 + 1.5 * iqr
        mask = (group["price"] >= lower) & (group["price"] <= upper)
        keep_mask.loc[group.index] = mask

    before = len(df)
    df = df[keep_mask]
    removal = before - len(df)
    print(f"  [{label}] Dropped {removal:,} IQR outliers ({removal/before*100:.1f}%)")
    print(f"  [{label}] Final: {len(df):,} rows")
    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add pre-computed columns useful for feature engineering."""
    has_pos3 = df["pos3"].notna() & (df["pos3"] != "")
    has_neg = df["neg"].notna() & (df["neg"] != "")

    df["pos_count"] = 2
    df.loc[has_pos3, "pos_count"] = 3

    df["has_neg"] = has_neg.astype(int)
    df["pattern"] = df["pos_count"].astype(str) + "p" + df["has_neg"].astype(str) + "n"

    df["is_unrolled"] = (df["rollCount"].fillna(0) == 0).astype(int)

    # Days since posting
    df["postDate"] = pd.to_datetime(df["postDate"], errors="coerce")
    now = pd.Timestamp.now(tz="UTC")
    if df["postDate"].dt.tz is None:
        try:
            df["postDate"] = df["postDate"].dt.tz_localize("UTC")
        except Exception:
            df["postDate"] = df["postDate"].dt.tz_localize(None)
            # Can't localize, just leave as-is with no tz
    if df["postDate"].dt.tz is not None:
        df["postDate"] = df["postDate"].dt.tz_convert("UTC")
    df["days_since_post"] = (now - df["postDate"]).dt.days

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary(df: pd.DataFrame, label: str):
    print(f"\n{'='*50}")
    print(f"{label} Summary")
    print(f"{'='*50}")
    print(f"Rows:              {len(df):,}")
    print(f"Unique weapons:    {df['weapon'].nunique():,}")
    print(f"Unique sellers:    {df['user'].nunique():,}")

    print(f"\nPrice distribution:")
    print(f"  Min:    {df['price'].min():>10,}")
    for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"  {pct}%:    {df['price'].quantile(pct/100):>10,.0f}")
    print(f"  Max:    {df['price'].max():>10,}")

    print(f"\nPattern distribution:")
    for p in sorted(df["pattern"].unique()):
        count = (df["pattern"] == p).sum()
        print(f"  {p}: {count:,} ({count/len(df)*100:.1f}%)")

    # Top weapons
    print(f"\nTop 10 weapons:")
    top = df["weapon"].value_counts().head(10)
    for weapon, count in top.items():
        avg = df[df["weapon"] == weapon]["price"].mean()
        print(f"  {weapon}: {count:,} listings (avg {avg:,.0f}p)")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()
    DATA_DIR.mkdir(exist_ok=True)

    # 1. Load certified traders
    bl_backup = load_names(BLACKLIST_BACKUP)
    bl_marketbot = load_names(BLACKLIST_MARKETBOT)
    print(f"blacklist.txt:  {len(bl_backup):,} names")
    print(f"blackList(1).txt: {len(bl_marketbot):,} names")
    print(f"Overlap: {len(bl_backup & bl_marketbot):,} names in both\n")

    # 2. Load databases
    print("Loading databases...")
    df_backup = load_backup(bl_backup)
    df_market = load_marketbot(bl_marketbot)

    # 3. Clean each
    print("\nCleaning...")
    df_backup = clean_df(df_backup, "backup")
    df_market = clean_df(df_market, "marketbot")

    # 4. Hold out test sets BEFORE IQR outlier removal
    #    Actually we already ran IQR. Let's split now.
    rng = np.random.RandomState(42)

    # 5% from backup
    backup_test_mask = rng.rand(len(df_backup)) < 0.05
    df_backup_test = df_backup[backup_test_mask].copy()
    df_backup_train = df_backup[~backup_test_mask].copy()
    print(f"\nbackup.db test set: {len(df_backup_test):,} rows (5%)")

    # 10% from marketbot
    market_test_mask = rng.rand(len(df_market)) < 0.10
    df_market_test = df_market[market_test_mask].copy()
    df_market_train = df_market[~market_test_mask].copy()
    print(f"marketbot.db test set: {len(df_market_test):,} rows (10%)")

    # 5. Add derived columns to all
    for label, d in [
        ("backup_train", df_backup_train),
        ("marketbot_train", df_market_train),
        ("backup_test", df_backup_test),
        ("marketbot_test", df_market_test),
    ]:
        add_derived_columns(d)

    # 6. Combine training sets
    df_train = pd.concat([df_backup_train, df_market_train], ignore_index=True)
    print(f"\nCombined training: {len(df_train):,} rows")

    # 7. Save
    print(f"\nSaving...")
    df_train.to_parquet(OUTPUT_PATH, index=False, compression="zstd")
    df_backup_test.to_parquet(TEST_BACKUP_PATH, index=False, compression="zstd")
    df_market_test.to_parquet(TEST_MARKETBOT_PATH, index=False, compression="zstd")

    print(f"  training.parquet:     {OUTPUT_PATH.stat().st_size/1024**2:.1f} MB")
    print(f"  test_backup.parquet:  {TEST_BACKUP_PATH.stat().st_size/1024**2:.1f} MB")
    print(f"  test_marketbot.parquet: {TEST_MARKETBOT_PATH.stat().st_size/1024**2:.1f} MB")

    # 8. Summary
    print_summary(df_train, "Training Set")
    print_summary(df_backup_test, "Test Set (backup 5%)")
    print_summary(df_market_test, "Test Set (marketbot 10%)")

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")


if __name__ == "__main__":
    main()

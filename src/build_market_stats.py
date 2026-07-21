"""
Compute per-weapon market statistics from training data and save as JSON.

Produces data/market_stats.json with per-weapon:
  - market_volume: log1p(listing_count) — low = niche, high = saturated
  - price_ceiling: p95/p50 spread — high = exponential upside, low = compressed
  - listing_count: raw count for reference

These are used as features during training and inference.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"

df = pd.read_parquet(DATA_DIR / "training.parquet")

stats = df.groupby("weapon").agg(
    listing_count=("price", "count"),
    p50=("price", "median"),
    p95=("price", lambda x: x.quantile(0.95)),
).reset_index()

stats["market_volume"] = np.log1p(stats["listing_count"])
stats["price_ceiling"] = stats["p95"] / stats["p50"].replace(0, 1)

# Clip extreme ceilings from tiny samples
stats["price_ceiling"] = stats["price_ceiling"].clip(0.5, 100.0)

lookup = {}
for _, row in stats.iterrows():
    lookup[row["weapon"]] = {
        "market_volume": round(row["market_volume"], 6),
        "price_ceiling": round(row["price_ceiling"], 6),
    }

# Global defaults for unseen weapons
all_vol = stats["market_volume"]
all_pc = stats["price_ceiling"]
defaults = {
    "market_volume": round(all_vol.median(), 6),
    "price_ceiling": round(all_pc.median(), 6),
}

output = {
    "weapons": lookup,
    "defaults": defaults,
    "_note": "market_volume = log1p(listing count), price_ceiling = p95/p50 spread",
}

with open(DATA_DIR / "market_stats.json", "w") as f:
    json.dump(output, f, indent=2)

# Print some examples
print(f"Saved {len(lookup)} weapons to data/market_stats.json")
print(f"Defaults: volume={defaults['market_volume']:.2f}, ceiling={defaults['price_ceiling']:.2f}x")
print()

for w in ["torid", "quartakk", "ocucor", "hirudo", "glaive"]:
    entry = lookup.get(w)
    if entry:
        print(f"  {w:20s}  volume={entry['market_volume']:.2f}  ceiling={entry['price_ceiling']:.2f}x")

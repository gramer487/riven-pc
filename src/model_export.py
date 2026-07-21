"""
Export trained XGBoost model as a pure-Python formula module.

Parses XGBoost JSON dump into compact flat node lists, then
generates src/model_formula.py which evaluates all trees
using only standard-library Python (no numpy, pandas, or xgboost).

Formula (confirmed by debug_model.py):
    log1p(price) = base_score + sum(leaf_values across all trees)
    price = expm1(log1p(price))

Leaf values in the JSON dump already incorporate the learning rate (eta).
No additional scaling is needed.
"""

import json
import math
import sys
from pathlib import Path

# Fix encoding for Greek path in working directory
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import xgboost as xgb

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_PATH = DATA_DIR / "model.json"
CONFIG_PATH = DATA_DIR / "feature_config.json"
OUTPUT_PATH = Path(__file__).parent / "model_formula.py"


def flatten_tree(tree_json: dict, feat_to_idx: dict) -> list:
    """Convert nested JSON tree to flat list indexed by nodeid.

    Each node: [feat_idx, threshold, yes, no, missing]
    Leaf nodes: [-1, value, -1, -1, -1]
    Categorical thresholds stored as sorted tuples.
    """
    nodes = {}

    def walk(node):
        nid = node["nodeid"]
        if "leaf" in node:
            nodes[nid] = (-1, node["leaf"], -1, -1, -1)
        else:
            feat = node["split"]
            feat_idx = feat_to_idx[feat]
            threshold = node["split_condition"]
            # Convert categorical list to sorted tuple for compact encoding
            if isinstance(threshold, list):
                threshold = tuple(sorted(int(x) for x in threshold))
            yes = node.get("yes", -1)
            no = node.get("no", -1)
            missing = node.get("missing", node.get("yes", -1))
            nodes[nid] = (feat_idx, threshold, yes, no, missing)
            for child in node.get("children", []):
                walk(child)

    walk(tree_json)

    max_id = max(nodes.keys())
    flat = []
    for i in range(max_id + 1):
        n = nodes.get(i)
        if n is None:
            # Gap fill with a zero-value leaf (unreachable, safe)
            flat.append((-1, 0.0, -1, -1, -1))
        else:
            flat.append(n)
    return flat


def encode_node(node: tuple) -> str:
    """Encode one node as a compact Python list literal."""
    if node[0] == -1:
        return f"[-1,{node[1]:.8g}]"

    feat_idx, threshold, yes, no, missing = node
    if isinstance(threshold, tuple):
        parts = ",".join(str(x) for x in threshold)
        # Single-element tuple needs trailing comma: (5,) not (5)
        if len(threshold) == 1:
            parts += ","
        thresh_str = f"({parts})"
    else:
        thresh_str = repr(threshold)

    # Omit missing when it equals yes (the common default)
    if missing == yes:
        return f"[{feat_idx},{thresh_str},{yes},{no}]"
    else:
        return f"[{feat_idx},{thresh_str},{yes},{no},{missing}]"


def encode_tree(tree: list) -> str:
    """Encode one tree as a compact Python list literal."""
    parts = [encode_node(n) for n in tree]
    return "[" + ",".join(parts) + "]"


def generate_module(
    trees: list,
    feature_order: list,
    numeric_features: list,
    base_score: float,
    num_trees: int,
    log_rmse: float,
) -> str:
    """Generate the full model_formula.py source."""
    trees_literal = ",\n    ".join(encode_tree(t) for t in trees[:num_trees])

    source = f'''"""
Pure-Python riven price formula — extracted from trained XGBoost model.

Zero dependencies beyond stdlib. No numpy, pandas, or xgboost needed.
{num_trees} trees, {len(feature_order)} features, base_score={base_score:.6f}.

Formula: log1p(price) = base_score + sum(leaf_values across all trees)
         price = expm1(log1p(price))

Leaf values already incorporate the learning rate (eta) — no scaling needed.
"""

import math

# ── Constants ────────────────────────────────────────────────────────────────

FEATURE_ORDER = {json.dumps(feature_order)}

NUMERIC_FEATURES = {json.dumps(numeric_features)}

BASE_SCORE = {base_score}

LOG_RMSE = {log_rmse}

# ── Tree ensemble ────────────────────────────────────────────────────────────
# Each tree is a list of nodes (index = nodeid). Nodes are:
#   [feat_idx, threshold, yes, no]        — when missing defaults to yes
#   [feat_idx, threshold, yes, no, missing] — when missing != yes
#   [-1, value]                            — leaf node
#
# Numeric thresholds: float  →  go left (yes) if val < threshold
# Categorical thresholds: tuple of int codes  →  go left (yes) if int(val) in tuple

TREES = [
    {trees_literal}
]


def predict_log_price(feature_vector):
    """Evaluate the full tree ensemble.

    Args:
        feature_vector: list of {len(feature_order)} feature values in FEATURE_ORDER order.
                       Use float('nan') for missing numeric values.

    Returns:
        log1p(price) — apply math.expm1() to get platinum price.
    """
    total = 0.0

    for tree_nodes in TREES:
        node = tree_nodes[0]  # start at root (nodeid 0)
        while node[0] != -1:  # while not leaf
            feat_idx = node[0]
            threshold = node[1]
            left = node[2]
            right = node[3]
            # missing child: node[4] when present and != yes, otherwise same as yes
            missing = node[4] if len(node) >= 5 else left

            val = feature_vector[feat_idx]

            # Missing value → go to missing child
            if val is None or (isinstance(val, float) and math.isnan(val)):
                node = tree_nodes[missing]
                continue

            if isinstance(threshold, tuple):
                # Categorical split: check if int(val) is in the set
                node = tree_nodes[left] if int(val) in threshold else tree_nodes[right]
            else:
                # Numeric split: val < threshold
                node = tree_nodes[left] if val < threshold else tree_nodes[right]

        total += node[1]  # leaf value

    return BASE_SCORE + total
'''
    return source


def main():
    print("Loading model...")
    model = xgb.Booster()
    model.load_model(str(MODEL_PATH))

    with open(CONFIG_PATH) as f:
        config = json.load(f)

    numeric_features = config["numeric_features"]
    categorical_features = config["categorical_features"]
    feature_order = numeric_features + categorical_features
    feat_to_idx = {f: i for i, f in enumerate(feature_order)}
    log_rmse = config["metrics"]["best_rmse_log"]

    # Extract base_score from model config
    # Stored as string like "[6.8493595E0]" — parse manually
    model_config = json.loads(model.save_config())
    bs_raw = (
        model_config.get("learner", {})
        .get("learner_model_param", {})
        .get("base_score", "[0.5]")
    )
    base_score = float(bs_raw.strip("[]"))

    n_trees = model.best_iteration
    print(f"  Trees: {n_trees} (best iteration)")
    print(f"  Features: {len(feature_order)} ({len(numeric_features)} numeric + {len(categorical_features)} categorical)")
    print(f"  Base score: {base_score:.6f}")

    # Dump all trees as JSON
    print("Dumping trees as JSON...")
    json_dumps = model.get_dump(dump_format="json")

    # Flatten each tree
    print(f"Flattening {len(json_dumps)} trees...")
    trees = []
    for i, jd in enumerate(json_dumps):
        tree_json = json.loads(jd)
        flat = flatten_tree(tree_json, feat_to_idx)
        trees.append(flat)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(json_dumps)}")

    # Generate module
    print(f"Generating model_formula.py...")
    source = generate_module(
        trees, feature_order, numeric_features, base_score, n_trees, log_rmse
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(source)

    size_mb = len(source) / (1024 * 1024)
    print(f"  Done: {size_mb:.1f} MB")

    # ── Validation ───────────────────────────────────────────────────────────
    print("\nValidating...")
    sys.path.insert(0, str(OUTPUT_PATH.parent))

    import importlib
    import model_formula
    importlib.reload(model_formula)

    import numpy as np

    json_dumps_full = model.get_dump(dump_format="json")

    def json_leaf_sum(vec):
        """Sum leaf values by directly walking JSON trees (ground truth)."""
        total = 0.0
        feat_to_idx_local = {f: i for i, f in enumerate(feature_order)}
        for jd in json_dumps_full[:n_trees]:
            tree = json.loads(jd)

            def walk(node):
                if "leaf" in node:
                    return node["leaf"]
                split = node.get("split_condition", 0)
                feat = node.get("split", "")
                children = node.get("children", [])
                if not children or len(children) < 2:
                    return 0.0
                idx = feat_to_idx_local.get(feat, -1)
                val = vec[idx] if idx >= 0 else None
                missing_id = node.get("missing", node.get("yes", 0))
                if isinstance(split, list):
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        next_id = missing_id
                    elif int(val) in split:
                        next_id = node.get("yes", children[0].get("nodeid", 0))
                    else:
                        next_id = node.get("no", children[1].get("nodeid", 0))
                else:
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        next_id = missing_id
                    elif float(val) < split:
                        next_id = node.get("yes", children[0].get("nodeid", 0))
                    else:
                        next_id = node.get("no", children[1].get("nodeid", 0))
                for child in children:
                    if child.get("nodeid") == next_id:
                        return walk(child)
                return 0.0

            total += walk(tree)
        return total

    all_ok = True
    rng = np.random.RandomState(42)
    max_json_diff = 0.0
    max_xgb_diff = 0.0

    for i in range(6):
        # Build a random-ish feature vector
        vec = [0.0] * len(feature_order)
        for j, fname in enumerate(feature_order):
            if fname in numeric_features:
                if fname == "days_since_post":
                    vec[j] = float("nan")
                elif fname in ("is_unrolled", "has_neg", "is_incarnon", "neg_is_harmless",
                               "pos1_in_best_tier", "pos2_in_best_tier", "pos3_in_best_tier",
                               "triple_A", "quad_A", "is_collector_roll",
                               "neg_kills_riven", "neg_good_for_weapon"):
                    vec[j] = float(rng.randint(0, 2))
                elif fname == "neg_csv_tier":
                    vec[j] = float(rng.randint(0, 100))
                elif fname == "neg_weight":
                    vec[j] = float(rng.randint(0, 11))
                elif fname == "neg_impact":
                    vec[j] = float(rng.randint(0, 11))
                elif fname in ("pos_count_in_csv", "s_pos_count", "n_pos"):
                    vec[j] = float(rng.randint(0, 4))
                elif fname == "dispo":
                    vec[j] = rng.uniform(0.5, 1.55)
                elif fname == "market_volume":
                    vec[j] = rng.uniform(1.0, 8.5)
                elif fname == "price_ceiling":
                    vec[j] = rng.uniform(1.0, 100.0)
                else:
                    vec[j] = rng.uniform(-5, 15)
            else:
                vec[j] = float(rng.randint(0, 5))

        formula_result = model_formula.predict_log_price(vec)

        # Ground truth: direct JSON tree walk
        json_result = base_score + json_leaf_sum(vec)
        json_diff = abs(formula_result - json_result)
        max_json_diff = max(max_json_diff, json_diff)

        # XGBoost reference (informational — known ~0.01-0.03 discrepancy)
        import pandas as pd
        row = {f: vec[j] for j, f in enumerate(feature_order)}
        X = pd.DataFrame([row])
        for f in numeric_features:
            if f in X.columns:
                X[f] = X[f].astype(float)
        for f in categorical_features:
            if f in X.columns:
                X[f] = X[f].astype(int)
        dmat = xgb.DMatrix(X, enable_categorical=True)
        xgb_result = float(model.predict(dmat, output_margin=True)[0])
        xgb_diff = abs(formula_result - xgb_result)
        max_xgb_diff = max(max_xgb_diff, xgb_diff)

        json_tag = "OK" if json_diff < 1e-8 else f"JSON DIFF: {json_diff:.2e}"
        xgb_tag = f"(vs XGB: {xgb_diff:.2e})"
        price_pct = math.expm1(abs(xgb_diff)) / math.expm1(abs(xgb_result)) * 100
        print(f"  Test {i}: formula={formula_result:.6f} [{json_tag}] {xgb_tag} ~{price_pct:.1f}% price")

        if json_diff >= 1e-8:
            all_ok = False

    print(f"\n  Max formula-JSON diff: {max_json_diff:.2e}")
    print(f"  Max formula-XGB diff:  {max_xgb_diff:.2e}")

    if all_ok:
        print("\nAll tests passed — formula matches JSON tree dump exactly.")
    else:
        print("\nWARNING: Formula does not match JSON tree dump. Investigate before deploying.")

    print("Model export complete.")


if __name__ == "__main__":
    main()

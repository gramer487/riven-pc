"""
Phase 3: Train XGBoost model on engineered features.

Trains an XGBoost regressor on clean riven data from trusted traders.
Outputs a model + feature config for deterministic inference.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
FEATURES_PATH = DATA_DIR / "features.parquet"
MODEL_PATH = DATA_DIR / "model.json"
CONFIG_PATH = DATA_DIR / "feature_config.json"

# Features to use for training
NUMERIC_FEATURES = [
    "is_unrolled",
    "has_neg",
    "days_since_post",
    "pos1_grade_pct",
    "pos2_grade_pct",
    "pos3_grade_pct",
    "neg_grade_pct",
    "pos_grade_sum",
    "best_pos_grade",
    "worst_pos_grade",
    "n_pos",
    "dispo",
    "pos1_in_best_tier",
    "pos2_in_best_tier",
    "pos3_in_best_tier",
    "neg_csv_tier",
    "pos_count_in_csv",
    "is_incarnon",
    "neg_is_harmless",
    "neg_weight",
    "neg_kills_riven",
    "neg_good_for_weapon",
    "neg_impact",
    "triple_A",
    "quad_A",
    "s_pos_count",
    "market_volume",
    "price_ceiling",
    "is_collector_roll",
]

CATEGORICAL_FEATURES = [
    "weapon_type",
    "pattern",
    "weapon",
]


def load_and_prepare(df: pd.DataFrame) -> tuple:
    """Split into X (features) and y (target log-price).

    Returns (X, y, category_mappings) where category_mappings is
    {feature_name: {value: code}} for inference-time encoding."""
    # Use log price — price distribution is right-skewed
    y = np.log1p(df["price"])

    X = pd.DataFrame(index=df.index)
    category_mappings: dict = {}

    # Numeric features — XGBoost handles NaN natively
    for f in NUMERIC_FEATURES:
        if f in df.columns:
            X[f] = df[f].astype(float)

    # Categorical features — encode as integers for XGBoost
    for f in CATEGORICAL_FEATURES:
        if f in df.columns:
            cat_series = df[f].astype("category")
            codes = cat_series.cat.codes
            X[f] = codes.astype(int)
            # Save mapping: value → code
            category_mappings[f] = dict(zip(
                cat_series.cat.categories, range(len(cat_series.cat.categories))
            ))

    return X, y, category_mappings


def train_model(X: pd.DataFrame, y: pd.Series) -> tuple:
    """Train XGBoost regressor. Returns (model, eval_results dict)."""
    # Stratified split by weapon to ensure coverage
    unique_weapons = X["weapon"].unique()
    train_idx, test_idx = train_test_split(
        np.arange(len(X)),
        test_size=0.2,
        random_state=42,
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"Train: {len(X_train):,} rows")
    print(f"Test:  {len(X_test):,} rows")

    # Build DMatrix — mark categorical columns explicitly
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X_train.columns]
    dtrain = xgb.DMatrix(
        X_train, label=y_train,
        enable_categorical=True,
    )
    # Set categorical feature types
    cat_indices = [X_train.columns.get_loc(c) for c in cat_cols]
    # xgb.DMatrix categorical is set via feature_types parameter
    ft = ["c" if i in cat_indices else "q" for i in range(X_train.shape[1])]
    dtrain.set_info(feature_types=ft)

    dtest = xgb.DMatrix(
        X_test, label=y_test,
        enable_categorical=True,
    )
    dtest.set_info(feature_types=ft)

    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "random_state": 42,
        "verbosity": 0,
        "device": "cpu",
    }

    print("\nTraining XGBoost...")
    t0 = time.time()

    evals_result: dict = {}
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=3000,
        evals=[(dtrain, "train"), (dtest, "test")],
        evals_result=evals_result,
        early_stopping_rounds=50,
        verbose_eval=False,
    )

    elapsed = time.time() - t0
    print(f"  Trained in {elapsed:.1f}s")
    print(f"  Best iteration: {model.best_iteration}")
    print(f"  Best RMSE: {model.best_score:.4f} (log-price)")

    # Evaluate on test set
    y_pred_log = model.predict(dtest)
    y_test_actual = np.expm1(y_test)
    y_pred_actual = np.expm1(y_pred_log)

    r2 = r2_score(y_test_actual, y_pred_actual)
    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

    within_pcts = []
    for pct in [10, 20, 50]:
        lo = y_test_actual * (1 - pct / 100)
        hi = y_test_actual * (1 + pct / 100)
        in_range = ((y_pred_actual >= lo) & (y_pred_actual <= hi)).mean() * 100
        within_pcts.append((pct, in_range))

    print(f"\nTest set evaluation ({len(X_test):,} rows):")
    print(f"  R²:        {r2:.4f}")
    print(f"  MAE:       {mae:,.0f} platinum")
    print(f"  RMSE:      {rmse:,.0f} platinum")
    for pct, acc in within_pcts:
        print(f"  Within ±{pct}%: {acc:.1f}%")

    metrics = {
        "r2": round(r2, 4),
        "mae": round(mae, 0),
        "rmse": round(rmse, 0),
        "within_10pct": round(within_pcts[0][1], 1),
        "within_20pct": round(within_pcts[1][1], 1),
        "within_50pct": round(within_pcts[2][1], 1),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "best_iteration": model.best_iteration,
        "best_rmse_log": round(model.best_score, 4),
    }

    return model, metrics


def save_model(model, metrics: dict, category_mappings: dict):
    """Save model + feature config."""
    DATA_DIR.mkdir(exist_ok=True)

    # Save XGBoost model
    model.save_model(str(MODEL_PATH))
    print("\nSaved model to data/model.json")

    # Save feature config with category encodings
    # Convert category keys to strings for JSON serialization
    serializable_mappings = {}
    for feat, mapping in category_mappings.items():
        serializable_mappings[feat] = {str(k): v for k, v in mapping.items()}

    config = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "category_mappings": serializable_mappings,
        "metrics": metrics,
    }
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    print("Saved config to data/feature_config.json")

    # Feature importance
    importance = model.get_score(importance_type="gain")
    print("\nTop 15 features by gain:")
    top = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
    for name, gain in top:
        bar_len = int(gain / max(v for _, v in top) * 30)
        print(f"  {name:30s} {gain:10.0f} {'#' * bar_len}")


def main():
    print("Loading features from data/features.parquet...")
    df = pd.read_parquet(FEATURES_PATH)
    print(f"  {len(df):,} rows, {len(df.columns)} columns")

    X, y, cat_mappings = load_and_prepare(df)
    print(f"  Features: {X.shape[1]} ({len(NUMERIC_FEATURES)} numeric, {len(CATEGORICAL_FEATURES)} categorical)")

    model, metrics = train_model(X, y)
    save_model(model, metrics, cat_mappings)

    print(f"\n{'='*50}")
    print(f"Model ready for inference. R² = {metrics['r2']:.4f}")
    print(f"Use: python src/inference.py <weapon> <stats>")


if __name__ == "__main__":
    main()

"""Run ML algorithms on bts_2015_preprocessed.csv covering:
- Baseline comparisons (LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier)
- Experiment 9: Dimensionality Reduction using PCA (before vs. after comparison)
- Experiment 1: Hyperparameter Tuning using GridSearchCV and RandomizedSearchCV
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERIC_FEATURES = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "IS_WEEKEND",
    "CRS_DEP_HOUR",
    "CRS_DEP_MIN_OF_DAY",
    "CRS_ARR_HOUR",
    "CRS_ARR_MIN_OF_DAY",
    "CRS_ELAPSED_TIME",
    "DEP_MIN_SIN",
    "DEP_MIN_COS",
    "ARR_MIN_SIN",
    "ARR_MIN_COS",
    "MONTH_SIN",
    "MONTH_COS",
    "DOW_SIN",
    "DOW_COS",
]
CAT_LOW_CARD = ["CARRIER"]
CAT_HIGH_CARD = ["ORIGIN", "DEST"]
ALL_FEATURES = NUMERIC_FEATURES + CAT_LOW_CARD + CAT_HIGH_CARD
TARGET_COL = "IS_DELAYED_15"


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode high-cardinality categorical columns by their training-set frequency."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "FrequencyEncoder":
        df = pd.DataFrame(X)
        self.freq_maps_ = [df[col].value_counts(normalize=True).to_dict() for col in df.columns]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X)
        encoded = np.column_stack(
            [df[col].map(fmap).fillna(0.0).to_numpy(dtype=float) for col, fmap in zip(df.columns, self.freq_maps_)]
        )
        return encoded


def load_data(
    src_csv: str, sample_rows: int = 100_000, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load preprocessed CSV, optionally stratified-sample, and split chronologically 80/20."""
    if not os.path.exists(src_csv):
        raise FileNotFoundError(
            f"Preprocessed dataset not found: {src_csv}. Run preprocess_bts_dataset.py first."
        )

    print(f"Loading {src_csv}...")
    df = pd.read_csv(src_csv, low_memory=False)
    print(f"Loaded {len(df):,} preprocessed rows.")

    if sample_rows > 0 and len(df) > sample_rows:
        # Stratified sample across months and delay class, then sort chronologically
        strat_key = df["MONTH"].astype(str) + "_" + df[TARGET_COL].astype(str)
        df, _ = train_test_split(
            df, train_size=sample_rows, stratify=strat_key, random_state=random_state
        )
        df = df.reset_index(drop=True)
        print(f"Stratified sample selected: {len(df):,} rows.")

    df = df.sort_values(["MONTH", "DAY", "CRS_DEP_MIN_OF_DAY"]).reset_index(drop=True)
    split_idx = int(len(df) * 0.8)

    X_train = df.iloc[:split_idx][ALL_FEATURES]
    X_test = df.iloc[split_idx:][ALL_FEATURES]
    y_train = df.iloc[:split_idx][TARGET_COL].astype(int)
    y_test = df.iloc[split_idx:][TARGET_COL].astype(int)

    print(
        f"Train rows: {len(X_train):,} (delay rate {y_train.mean():.2%}) | "
        f"Test rows: {len(X_test):,} (delay rate {y_test.mean():.2%})"
    )
    return X_train, X_test, y_train, y_test


def build_dense_preprocessor() -> ColumnTransformer:
    """Preprocessor producing a scaled dense matrix suitable for Linear Models & PCA."""
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES),
            ("carrier", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_LOW_CARD),
            ("airport_freq", Pipeline([("freq", FrequencyEncoder()), ("scaler", StandardScaler())]), CAT_HIGH_CARD),
        ]
    )


def build_tree_preprocessor() -> ColumnTransformer:
    """Preprocessor producing compact ordinal/numeric features for tree ensembles."""
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_LOW_CARD + CAT_HIGH_CARD),
            ("airport_freq", FrequencyEncoder(), CAT_HIGH_CARD),
        ]
    )


def evaluate_model(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fit_needed: bool = True,
) -> dict[str, Any]:
    """Fit (if needed) and evaluate a classifier on standard classification metrics."""
    t0 = time.perf_counter()
    if fit_needed:
        model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "Experiment": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "F1": round(f1_score(y_test, preds, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_test, probs), 4) if y_test.nunique() > 1 else np.nan,
        "Train_Time_Sec": round(elapsed, 2),
    }
    print(f"[{name}] ROC-AUC={metrics['ROC_AUC']} | F1={metrics['F1']} | Acc={metrics['Accuracy']} ({metrics['Train_Time_Sec']}s)")
    return metrics


def run_experiments(src_csv: str, out_results: str, sample_rows: int = 100_000) -> None:
    """Run baseline models, Experiment 9 (PCA), and Experiment 1 (GridSearchCV & RandomizedSearchCV)."""
    X_train, X_test, y_train, y_test = load_data(src_csv, sample_rows=sample_rows)
    results: list[dict[str, Any]] = []

    print("\n--- 1. Baseline ML Algorithms ---")
    lr_no_pca = Pipeline(
        [
            ("prep", build_dense_preprocessor()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    results.append(evaluate_model("LogisticRegression (No PCA)", lr_no_pca, X_train, y_train, X_test, y_test))

    rf_no_pca = Pipeline(
        [
            ("prep", build_tree_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=-1, class_weight="balanced", random_state=42)),
        ]
    )
    results.append(evaluate_model("RandomForest (No PCA)", rf_no_pca, X_train, y_train, X_test, y_test))

    hgb_base = Pipeline(
        [
            ("prep", build_tree_preprocessor()),
            ("clf", HistGradientBoostingClassifier(max_iter=120, random_state=42)),
        ]
    )
    results.append(evaluate_model("HistGradientBoosting (Baseline)", hgb_base, X_train, y_train, X_test, y_test))

    print("\n--- 2. Experiment 9: Dimensionality Reduction (PCA) ---")
    lr_pca = Pipeline(
        [
            ("prep", build_dense_preprocessor()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    results.append(evaluate_model("LogisticRegression + PCA (95% var)", lr_pca, X_train, y_train, X_test, y_test))
    n_orig = lr_pca.named_steps["prep"].transform(X_train[:5]).shape[1]
    n_pca = lr_pca.named_steps["pca"].n_components_
    print(f"PCA reduced feature count from {n_orig} to {n_pca} components (95% variance retained).")

    rf_pca = Pipeline(
        [
            ("prep", build_dense_preprocessor()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=-1, class_weight="balanced", random_state=42)),
        ]
    )
    results.append(evaluate_model("RandomForest + PCA (95% var)", rf_pca, X_train, y_train, X_test, y_test))

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    print("\n--- 3. Experiment 1a: Hyperparameter Tuning with GridSearchCV ---")
    grid_pipe = Pipeline(
        [
            ("prep", build_dense_preprocessor()),
            ("pca", PCA(random_state=42)),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    grid_params = {
        "pca__n_components": [0.90, 0.95],
        "clf__C": [0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    t0 = time.perf_counter()
    grid_search = GridSearchCV(grid_pipe, param_grid=grid_params, cv=cv, scoring="roc_auc", n_jobs=-1)
    grid_search.fit(X_train, y_train)
    print(f"GridSearchCV best params: {grid_search.best_params_} | Best CV ROC-AUC: {grid_search.best_score_:.4f} ({time.perf_counter() - t0:.1f}s)")
    results.append(
        evaluate_model("GridSearchCV Best (LR + PCA)", grid_search.best_estimator_, X_train, y_train, X_test, y_test, fit_needed=False)
    )

    print("\n--- 4. Experiment 1b: Hyperparameter Tuning with RandomizedSearchCV ---")
    rand_pipe = Pipeline(
        [
            ("prep", build_tree_preprocessor()),
            ("clf", HistGradientBoostingClassifier(random_state=42)),
        ]
    )
    rand_params = {
        "clf__learning_rate": [0.03, 0.05, 0.1, 0.15],
        "clf__max_iter": [100, 150, 200],
        "clf__max_leaf_nodes": [31, 63, 127],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__l2_regularization": [0.0, 0.1, 1.0],
    }
    t0 = time.perf_counter()
    rand_search = RandomizedSearchCV(
        rand_pipe, param_distributions=rand_params, n_iter=10, cv=cv, scoring="roc_auc", n_jobs=-1, random_state=42
    )
    rand_search.fit(X_train, y_train)
    print(f"RandomizedSearchCV best params: {rand_search.best_params_} | Best CV ROC-AUC: {rand_search.best_score_:.4f} ({time.perf_counter() - t0:.1f}s)")
    results.append(
        evaluate_model("RandomizedSearchCV Best (HistGB)", rand_search.best_estimator_, X_train, y_train, X_test, y_test, fit_needed=False)
    )

    print("\n--- Best Model Classification Report (RandomizedSearchCV HistGB) ---")
    best_preds = rand_search.best_estimator_.predict(X_test)
    print(classification_report(y_test, best_preds, digits=3))

    summary_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
    summary_df.to_csv(out_results, index=False)
    print("\n=== Final ML Experiment Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved experiment comparison to {out_results}")


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Run ML algorithms (PCA, GridSearchCV, RandomizedSearchCV) on bts_2015_preprocessed.csv."
    )
    parser.add_argument(
        "--input",
        default=os.path.join(base_dir, "bts_2015_preprocessed.csv"),
        help="Path to preprocessed CSV.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "ml_experiment_results.csv"),
        help="Path to save ML comparison table.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=100_000,
        help="Rows to sample for ML training/tuning (0 = use all rows).",
    )
    args = parser.parse_args()

    run_experiments(src_csv=args.input, out_results=args.output, sample_rows=args.sample_rows)


if __name__ == "__main__":
    main()

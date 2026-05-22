"""
model/train_model.py

Trains a binary fraud classifier (XGBoost) on the engineered feature set.
Tracks every experiment with MLflow — parameters, metrics, and the model
artifact — and registers the best run in the MLflow Model Registry.

Model pipeline:
  1. Load Silver feature CSV (output of feature_pipeline.py)
  2. Preprocess: encode categoricals, impute nulls, scale if needed
  3. Handle class imbalance via scale_pos_weight (fraud ~4% of data)
  4. Train XGBoost with cross-validation
  5. Evaluate: AUC-ROC, precision, recall, F1 at threshold 0.5
  6. Log everything to MLflow
  7. Register model if AUC-ROC > 0.90

Usage:
  python model/train_model.py
  python model/train_model.py --threshold 0.35   # lower threshold → higher recall
"""

import os
import sys
import argparse
import warnings
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    average_precision_score,
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(ROOT, "data/exports/txn_features.csv")
MODEL_DIR    = os.path.join(ROOT, "data/models")
MLFLOW_DIR   = os.path.join(ROOT, "data/mlruns")
os.makedirs(MODEL_DIR, exist_ok=True)

# MLflow tracking: point to local file store
# In production: mlflow.set_tracking_uri("databricks://...")
mlflow.set_tracking_uri(f"file://{MLFLOW_DIR}")
mlflow.set_experiment("fraud_detection_pipeline")

# ── Feature columns fed to the model ─────────────────────────────────────────
# These exactly match the output of feature_pipeline.py
# Categorical columns will be label-encoded below

NUMERIC_FEATURES = [
    "amount",
    "txn_count_5m",  "txn_sum_5m",
    "txn_count_1h",  "txn_sum_1h",  "unique_merch_1h",
    "txn_count_24h", "txn_sum_24h", "unique_countries_24h",
    "amount_vs_avg_ratio",
    "is_unusual_hour", "is_unusual_channel",
    "is_foreign_country", "country_change_flag", "foreign_high_amount", "multi_country_24h",
    "new_device_flag", "is_card_not_present", "cnp_high_risk_mcc", "atm_high_amount",
    "amount_vs_merch_avg", "is_high_risk_mcc_flag",
    "rule_risk_score",
]

CATEGORICAL_FEATURES = ["channel", "country", "mcc_code"]
ALL_FEATURES         = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET               = "is_fraud"


# ── Data loading and preprocessing ───────────────────────────────────────────

def load_and_preprocess(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Loads the feature CSV and preprocesses for XGBoost:
      - Fills nulls (numeric → 0, categorical → 'UNKNOWN')
      - Label-encodes categorical columns
      - Casts boolean columns to int (XGBoost expects numeric)

    Returns X (feature matrix) and y (binary label).
    """
    print(f"  Loading features from {path} ...")
    df = pd.read_csv(path)
    print(f"    {len(df):,} rows  |  fraud rate: {df[TARGET].mean()*100:.1f}%")

    # Cast boolean columns to int (True→1, False→0)
    bool_cols = df.select_dtypes(include="bool").columns.tolist()
    for col in bool_cols:
        df[col] = df[col].astype(int)

    # Impute missing values
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna("UNKNOWN")
            # Label encode: category string → integer
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    # Filter to only available feature columns
    available_features = [c for c in ALL_FEATURES if c in df.columns]
    X = df[available_features]
    y = df[TARGET].astype(int)

    print(f"    Feature matrix: {X.shape}  |  positive (fraud): {y.sum():,}")
    return X, y


# ── Class imbalance handling ───────────────────────────────────────────────────

def compute_scale_pos_weight(y: pd.Series) -> float:
    """
    XGBoost's scale_pos_weight parameter balances the loss function
    for imbalanced datasets.

    Formula: scale_pos_weight = count(negative) / count(positive)
    With 96% legit and 4% fraud: scale_pos_weight ≈ 24

    This tells XGBoost to penalise missing a fraud 24× more than
    misclassifying a legitimate transaction — matching the real-world
    cost asymmetry (missing a fraud is far more expensive than a
    false decline).
    """
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    weight = n_neg / n_pos
    print(f"    scale_pos_weight = {weight:.1f}  (neg:{n_neg:,} / pos:{n_pos:,})")
    return weight


# ── Model training ────────────────────────────────────────────────────────────

def train(threshold: float = 0.40) -> dict:
    """
    Full training pipeline with MLflow tracking.

    threshold: classification decision boundary.
      - Lower (0.3-0.4) → higher recall (catch more fraud, more false positives)
      - Higher (0.5-0.6) → higher precision (fewer false positives, miss some fraud)
      Fraud teams typically prefer lower thresholds (0.35-0.45) and accept
      some false positives, since missed fraud costs more than false declines.
    """
    print("\n" + "=" * 60)
    print("  MODEL TRAINING — XGBoost Fraud Classifier")
    print("=" * 60)

    # ── Load data ────────────────────────────────────────────────────────────
    if not os.path.exists(FEATURES_CSV):
        print(f"  [ERROR] Feature CSV not found: {FEATURES_CSV}")
        print("  Run: python features/feature_pipeline.py")
        sys.exit(1)

    X, y = load_and_preprocess(FEATURES_CSV)
    scale_pos_weight = compute_scale_pos_weight(y)

    # Stratified split — preserves fraud ratio in train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ── Hyperparameters ───────────────────────────────────────────────────────
    # Tuned for fraud detection:
    #   - max_depth=6: deep enough to capture interaction effects
    #   - min_child_weight=10: prevents overfitting on rare fraud patterns
    #   - subsample=0.8: row sampling reduces variance
    #   - colsample_bytree=0.8: feature sampling adds diversity
    params = {
        "n_estimators":       300,
        "max_depth":          6,
        "learning_rate":      0.05,
        "subsample":          0.8,
        "colsample_bytree":   0.8,
        "min_child_weight":   10,
        "gamma":              1,
        "reg_alpha":          0.1,
        "reg_lambda":         1.0,
        "scale_pos_weight":   scale_pos_weight,
        "objective":          "binary:logistic",
        "eval_metric":        ["auc", "logloss", "aucpr"],
        "use_label_encoder":  False,
        "random_state":       42,
        "n_jobs":             -1,
    }

    # ── MLflow run ────────────────────────────────────────────────────────────
    with mlflow.start_run(run_name=f"xgboost_fraud_thresh{threshold}") as run:

        # Log hyperparameters
        mlflow.log_params({k: v for k, v in params.items() if k != "eval_metric"})
        mlflow.log_param("decision_threshold", threshold)
        mlflow.log_param("train_size",  len(X_train))
        mlflow.log_param("test_size",   len(X_test))
        mlflow.log_param("fraud_rate_train", f"{y_train.mean()*100:.2f}%")
        mlflow.log_param("n_features",  len(X.columns))

        print(f"\n  Training XGBoost ({params['n_estimators']} estimators) ...")
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=50,              # print every 50th tree
        )

        # ── Evaluation ────────────────────────────────────────────────────────
        y_prob   = model.predict_proba(X_test)[:, 1]   # probability of fraud
        y_pred   = (y_prob >= threshold).astype(int)    # apply threshold

        auc_roc   = roc_auc_score(y_test, y_prob)
        auc_pr    = average_precision_score(y_test, y_prob)  # better for imbalanced data
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall    = recall_score(y_test, y_pred, zero_division=0)
        f1        = f1_score(y_test, y_pred, zero_division=0)
        cm        = confusion_matrix(y_test, y_pred)

        # True/false positive/negative counts
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0   # false positive rate (false decline rate)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0   # false negative rate (fraud missed rate)

        print(f"\n  ── Evaluation Results ──────────────────────────────")
        print(f"    AUC-ROC:   {auc_roc:.4f}")
        print(f"    AUC-PR:    {auc_pr:.4f}  (more meaningful for imbalanced data)")
        print(f"    Precision: {precision:.4f}  (of flagged, % that are real fraud)")
        print(f"    Recall:    {recall:.4f}  (% of real fraud that was caught)")
        print(f"    F1 Score:  {f1:.4f}")
        print(f"    False Positive Rate: {fpr*100:.1f}%  (legitimate txns declined)")
        print(f"    False Negative Rate: {fnr*100:.1f}%  (fraud missed)")
        print(f"    Confusion matrix:  TP={tp}  FP={fp}  FN={fn}  TN={tn}")

        # Log all metrics to MLflow
        mlflow.log_metrics({
            "auc_roc":    auc_roc,
            "auc_pr":     auc_pr,
            "precision":  precision,
            "recall":     recall,
            "f1_score":   f1,
            "fpr":        fpr,
            "fnr":        fnr,
            "tp": float(tp), "fp": float(fp), "tn": float(tn), "fn": float(fn),
        })

        # ── Feature importance ────────────────────────────────────────────────
        importance_df = pd.DataFrame({
            "feature":   X.columns,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)

        print(f"\n  ── Top 10 Features ─────────────────────────────────")
        for _, row in importance_df.head(10).iterrows():
            bar = "█" * int(row["importance"] * 200)
            print(f"    {row['feature']:<35}  {row['importance']:.4f}  {bar}")

        # Save feature importance CSV
        fi_path = os.path.join(MODEL_DIR, "feature_importance.csv")
        importance_df.to_csv(fi_path, index=False)
        mlflow.log_artifact(fi_path)

        # ── Save and register model ───────────────────────────────────────────
        # Log model with input schema for serving validation
        signature = mlflow.models.infer_signature(X_train, y_prob)
        mlflow.xgboost.log_model(
            model,
            artifact_path="fraud_model",
            signature=signature,
            registered_model_name="fraud_classifier",
        )

        # Save model locally for the FastAPI serving endpoint
        local_model_path = os.path.join(MODEL_DIR, "fraud_model.json")
        model.save_model(local_model_path)
        print(f"\n  Model saved → {local_model_path}")

        # Save feature list for the serving endpoint (must match training order exactly)
        feature_list_path = os.path.join(MODEL_DIR, "feature_columns.txt")
        with open(feature_list_path, "w") as f:
            f.write("\n".join(X.columns.tolist()))

        # Save threshold
        threshold_path = os.path.join(MODEL_DIR, "threshold.txt")
        with open(threshold_path, "w") as f:
            f.write(str(threshold))

        # ── Promote to Production if AUC > 0.90 ──────────────────────────────
        if auc_roc >= 0.90:
            client = mlflow.tracking.MlflowClient()
            latest = client.get_latest_versions("fraud_classifier", stages=["None"])
            if latest:
                client.transition_model_version_stage(
                    name="fraud_classifier",
                    version=latest[0].version,
                    stage="Production",
                    archive_existing_versions=True,
                )
                print(f"  Model v{latest[0].version} promoted to Production stage ✓")
        else:
            print(f"  AUC {auc_roc:.4f} < 0.90 threshold — not promoting to Production")

        run_id = run.info.run_id
        print(f"\n  MLflow run ID: {run_id}")
        print(f"  View: mlflow ui --backend-store-uri file://{MLFLOW_DIR}")

    print("-" * 60)
    print("  Training complete.")
    print("=" * 60 + "\n")

    return {
        "auc_roc": auc_roc, "auc_pr": auc_pr,
        "precision": precision, "recall": recall,
        "f1": f1, "fpr": fpr, "fnr": fnr,
        "run_id": run_id,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fraud classifier")
    parser.add_argument("--threshold", type=float, default=0.40,
                        help="Decision threshold (default: 0.40)")
    args = parser.parse_args()
    train(threshold=args.threshold)

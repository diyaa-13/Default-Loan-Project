"""
train_pipeline.py
-----------------
Run this ONCE to train all models and save artifacts to disk.
Usage:
    python train_pipeline.py --data cs-training.csv

All outputs (models, SHAP values, metrics, fairness results) are saved
as .pkl files so the Streamlit app loads instantly without retraining.
"""

import argparse
import joblib
import os
import numpy as np
import pandas as pd

from preprocessing import load_data, preprocess, get_eda_stats, FEATURE_COLS
from model import train_logistic, train_xgboost, evaluate_model, save_models
from explainability import get_shap_explainer, compute_shap_values, shap_feature_importance
from fairness import run_fairness_audit, run_mitigation


def main(data_path: str):
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    print("=" * 55)
    print("  LOAN DEFAULT PREDICTION — TRAINING PIPELINE")
    print("=" * 55)

    # ── 1. Load & EDA ────────────────────────────────────────────────────
    print("\n[1/6] Loading data...")
    df = load_data(data_path)
    eda_stats = get_eda_stats(df)
    joblib.dump(eda_stats, "models/eda_stats.pkl")
    joblib.dump(df, "models/raw_df.pkl")
    print(f"  Rows: {eda_stats['total_rows']:,}  |  Default rate: {eda_stats['default_rate']}%")

    # ── 2. Preprocessing ─────────────────────────────────────────────────
    print("\n[2/6] Preprocessing (impute → split → scale → SMOTE)...")
    X_train, X_test, y_train, y_test, scaler, imputer = preprocess(df)

    # Also keep unscaled test ages for fairness audit
    df_clean = df[df["age"].between(18, 100)].copy()
    # Rebuild test index — match the split in preprocess()
    from sklearn.model_selection import train_test_split
    from sklearn.impute import SimpleImputer
    imp_temp = SimpleImputer(strategy="median")
    X_all = pd.DataFrame(imp_temp.fit_transform(df_clean[FEATURE_COLS]), columns=FEATURE_COLS)
    _, _, _, _, idx_test = [None]*4 + [None]  # placeholder
    X_all_idx = X_all.copy()
    X_all_idx.index = df_clean.index
    y_all = df_clean["SeriousDlqin2yrs"]
    _, X_test_raw, _, y_test_check = train_test_split(
        X_all_idx, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    ages_test = X_test_raw["age"]
    ages_train_df = X_all_idx.drop(X_test_raw.index)["age"]
    # y for unscaled train
    y_train_full = y_all.drop(X_test_raw.index).reset_index(drop=True)

    joblib.dump(ages_test.reset_index(drop=True), "models/ages_test.pkl")

    # ── 3. Train models ──────────────────────────────────────────────────
    print("\n[3/6] Training models...")
    lr_model = train_logistic(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)
    save_models(lr_model, xgb_model)

    # ── 4. Evaluate ──────────────────────────────────────────────────────
    print("\n[4/6] Evaluating models...")
    lr_metrics = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    # Remove non-serialisable numpy arrays before pickling ROC curve
    for m in [lr_metrics, xgb_metrics]:
        m["y_proba"] = m["y_proba"].tolist()
        m["y_pred"] = m["y_pred"].tolist()
    joblib.dump(lr_metrics, "models/lr_metrics.pkl")
    joblib.dump(xgb_metrics, "models/xgb_metrics.pkl")

    # ── 5. SHAP explainability ───────────────────────────────────────────
    print("\n[5/6] Computing SHAP values (this may take ~1-2 min)...")
    explainer = get_shap_explainer(xgb_model, X_train)
    # Compute on a 1000-row sample for speed
    sample_idx = np.random.choice(len(X_test), min(1000, len(X_test)), replace=False)
    X_shap_sample = X_test.iloc[sample_idx].reset_index(drop=True)
    shap_values = compute_shap_values(explainer, X_shap_sample)
    shap_importance = shap_feature_importance(shap_values)

    joblib.dump(explainer, "models/shap_explainer.pkl")
    joblib.dump(shap_values, "models/shap_values.pkl")
    joblib.dump(shap_importance, "models/shap_importance.pkl")
    joblib.dump(X_shap_sample, "models/X_shap_sample.pkl")
    print(f"  Top feature: {shap_importance.iloc[0]['display_name']} (mean |SHAP| = {shap_importance.iloc[0]['mean_shap']:.4f})")

    # ── 6. Fairness audit + mitigation ───────────────────────────────────
    print("\n[6/6] Running fairness audit & mitigation...")
    fairness_results = run_fairness_audit(xgb_model, X_test, y_test, ages_test.reset_index(drop=True))

    # For mitigation we need unscaled training features + train ages
    from sklearn.preprocessing import StandardScaler as SS
    sc2 = SS()
    X_train_unmit = pd.DataFrame(sc2.fit_transform(ages_train_df.to_frame()), columns=["age"])  # placeholder; use X_train
    mitigation_results = run_mitigation(
        xgb_model,
        X_train, y_train,
        # Map train ages back: use X_train age column (already scaled but consistent)
        pd.Series(X_train["age"].values),
        X_test, y_test,
        ages_test.reset_index(drop=True),
    )

    joblib.dump(fairness_results, "models/fairness_results.pkl")
    joblib.dump(mitigation_results, "models/mitigation_results.pkl")

    print("\n" + "=" * 55)
    print("  PIPELINE COMPLETE — all artifacts saved to models/")
    print("  Run: streamlit run app.py")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="cs-training.csv", help="Path to the CSV dataset")
    args = parser.parse_args()
    main(args.data)

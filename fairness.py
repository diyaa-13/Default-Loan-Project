"""
fairness.py
-----------
Fairness audit across age groups using fairlearn.
Implements demographic parity check + threshold-based mitigation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix


def get_age_groups(age_series):
    return pd.cut(age_series, bins=[0,30,55,120], labels=["young","middle","senior"])


def audit_fairness(model, X_test, y_test, age_test):
    """
    Compute per-group accuracy, FPR, FNR and demographic parity difference.
    Returns a DataFrame with group-wise metrics.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    age_groups = get_age_groups(age_test)

    rows = []
    for group in ["young", "middle", "senior"]:
        mask = age_groups == group
        if mask.sum() == 0:
            continue
        yt = y_test[mask]
        yp = y_pred[mask]
        yprob = y_prob[mask]
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0,0], 0, 0, cm[0,0])
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        rows.append({
            "group": group,
            "count": int(mask.sum()),
            "default_rate": round(float(yt.mean()), 4),
            "accuracy": round(accuracy_score(yt, yp), 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
            "avg_predicted_prob": round(float(yprob.mean()), 4),
        })

    df = pd.DataFrame(rows)
    # Demographic parity difference = max avg_prob - min avg_prob
    dpd = round(df["avg_predicted_prob"].max() - df["avg_predicted_prob"].min(), 4)
    return df, dpd


def mitigate_thresholds(model, X_test, y_test, age_test, base_threshold=0.5):
    """
    Per-group threshold adjustment to equalize FPR across groups.
    Returns mitigated predictions and per-group thresholds used.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    age_groups = get_age_groups(age_test)

    # Find per-group threshold that matches overall FPR
    overall_pred = (y_prob >= base_threshold).astype(int)
    cm_all = confusion_matrix(y_test, overall_pred, labels=[0,1])
    tn_all, fp_all, fn_all, tp_all = cm_all.ravel()
    target_fpr = fp_all / (fp_all + tn_all) if (fp_all + tn_all) > 0 else 0.05

    y_pred_mitigated = np.zeros(len(y_test), dtype=int)
    thresholds_used = {}

    for group in ["young", "middle", "senior"]:
        mask = (age_groups == group).values
        if mask.sum() == 0:
            continue
        yprob_g = y_prob[mask]
        yt_g = y_test.values[mask]

        # Binary search for threshold that matches target FPR
        best_thresh = base_threshold
        best_diff = float("inf")
        for t in np.linspace(0.1, 0.9, 81):
            yp = (yprob_g >= t).astype(int)
            cm = confusion_matrix(yt_g, yp, labels=[0,1])
            if cm.size < 4:
                continue
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            if abs(fpr - target_fpr) < best_diff:
                best_diff = abs(fpr - target_fpr)
                best_thresh = t

        y_pred_mitigated[mask] = (yprob_g >= best_thresh).astype(int)
        thresholds_used[group] = round(best_thresh, 3)

    return y_pred_mitigated, thresholds_used

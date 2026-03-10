"""
Ensemble Model for Diabetic Retinopathy Detection
==================================================
Dataset : Kaggle Diabetic Retinopathy Detection
Base     : Random Forest | LinearSVM | Logistic Regression
Strategy : Soft Voting + Hard Voting (compared)
Feat sets: Union (220) vs Intersection (7) — compared

Python 3.14 fix:
  - cross_validate / cross_val_score COMPLETELY removed
  - CV implemented as a plain Python for-loop (zero joblib involvement)
  - RandomForest n_jobs=-1 removed to avoid any multiprocessing
  - All parallelism eliminated to guarantee no deadlock
"""

import os
import copy
import pickle
import warnings
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble        import RandomForestClassifier, VotingClassifier
from sklearn.svm             import LinearSVC
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.linear_model    import LogisticRegression
from sklearn.preprocessing   import StandardScaler, label_binarize
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics         import (
    classification_report, confusion_matrix,
    cohen_kappa_score, roc_curve, auc,
)
from imblearn.over_sampling  import SMOTE
from imblearn.pipeline       import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
UNION_CSV     = r"C:\Users\navee\Downloads\train.zip.001\features\ensemble_selected_features.csv"
INTERSECT_CSV = r"C:\Users\navee\Downloads\train.zip.001\features\intersection_selected_features.csv"
OUTPUT_DIR    = r"C:\Users\navee\Downloads\train.zip.001\features\ensemble_results"

RANDOM_STATE  = 42
CV_FOLDS      = 3
TEST_SIZE     = 0.2

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def ts():
    return datetime.now().strftime("%H:%M:%S")


def _qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def safe_smote(y_series):
    k = min(5, int(y_series.value_counts().min()) - 1)
    k = max(k, 1)
    return SMOTE(random_state=RANDOM_STATE, k_neighbors=k)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

def load_dataset(csv_path, label="dataset"):
    print(f"[{ts()}] Loading {label}...")
    df = pd.read_csv(csv_path)
    y  = df["level"].astype(int)
    X  = df.drop(columns=["level"])
    print(f"  {X.shape[0]} samples | {X.shape[1]} features")
    dist = y.value_counts().sort_index()
    print(f"  Class dist: { {int(k): int(v) for k,v in dist.items()} }")
    return X, y

# ─────────────────────────────────────────────
# 2. BASE MODELS  (no n_jobs anywhere)
# ─────────────────────────────────────────────

def build_base_models():
    rf = RandomForestClassifier(
        n_estimators=100,          # reduced for speed
        max_depth=20,
        min_samples_split=4,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,                  # serial only — no multiprocessing
    )
    linear_svc = LinearSVC(
        C=0.1, max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    svm_cal = CalibratedClassifierCV(linear_svc, cv=3, method="sigmoid")

    lr = LogisticRegression(
        C=1.0, max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=RANDOM_STATE,
        n_jobs=1,                  # serial only
    )
    return [("RandomForest", rf), ("SVM", svm_cal), ("LogisticRegression", lr)]

# ─────────────────────────────────────────────
# 3. PIPELINE
# ─────────────────────────────────────────────

def build_pipeline(voting_clf, y_ref):
    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote",  safe_smote(y_ref)),
        ("model",  voting_clf),
    ])

# ─────────────────────────────────────────────
# 4. MANUAL CV  (pure Python loop — zero joblib)
# ─────────────────────────────────────────────

def manual_cross_val_qwk(X, y, voting_clf, n_splits=3):
    """
    Replaces cross_validate entirely.
    Fits and scores each fold in a plain for-loop.
    No joblib, no parallelism, no pickling issues.
    """
    skf    = StratifiedKFold(n_splits=n_splits, shuffle=True,
                             random_state=RANDOM_STATE)
    scores = []
    X_arr  = X.values
    y_arr  = y.values

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr), 1):
        print(f"    [{ts()}] CV fold {fold_idx}/{n_splits} ...", end=" ", flush=True)
        t_fold = time.time()

        X_tr_f, y_tr_f = X_arr[train_idx], y_arr[train_idx]
        X_val_f, y_val_f = X_arr[val_idx], y_arr[val_idx]

        # build a fresh pipeline for each fold
        pipe_f = build_pipeline(copy.deepcopy(voting_clf),
                                pd.Series(y_tr_f))
        pipe_f.fit(X_tr_f, y_tr_f)
        y_pred_f = pipe_f.predict(X_val_f)
        score    = _qwk(y_val_f, y_pred_f)
        scores.append(score)
        print(f"QWK={score:.4f}  ({time.time()-t_fold:.1f}s)")

    return np.array(scores)

# ─────────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, classes, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=[f"G{c}" for c in classes],
                yticklabels=[f"G{c}" for c in classes])
    plt.title(title, fontsize=12)
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.close()
    print(f"  [SAVED] Confusion matrix  → {save_path}")


def plot_roc_curves(y_true, y_prob, classes, title, save_path):
    y_bin = label_binarize(y_true, classes=classes)
    plt.figure(figsize=(9, 6))
    for i, cls in enumerate(classes):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        plt.plot(fpr, tpr, lw=1.8,
                 label=f"Grade {cls} (AUC={auc(fpr,tpr):.2f})")
    plt.plot([0,1],[0,1],"k--", lw=1)
    plt.xlim([0,1]); plt.ylim([0,1.02])
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title(title, fontsize=12)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.close()
    print(f"  [SAVED] ROC curve         → {save_path}")


def plot_rf_importance(pipeline, feature_names, save_path, top_n=30):
    try:
        rf_model    = dict(pipeline.named_steps["model"].named_estimators_)["RandomForest"]
        importances = rf_model.feature_importances_
        idx = np.argsort(importances)[::-1][:top_n]
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances[idx],
                    y=[feature_names[i] for i in idx],
                    palette="viridis")
        plt.title(f"Top {top_n} RF Feature Importances", fontsize=12)
        plt.xlabel("Importance"); plt.tight_layout()
        plt.savefig(save_path, dpi=150); plt.close()
        print(f"  [SAVED] Feature importance → {save_path}")
    except Exception as e:
        print(f"  [WARN] Feature importance skipped: {e}")

# ─────────────────────────────────────────────
# 6. EVALUATE ONE COMBINATION
# ─────────────────────────────────────────────

def evaluate_combination(X, y, voting_name, voting_clf,
                          feat_set_name, results_list, best_tracker):
    t0 = time.time()
    print(f"\n{'─'*55}")
    print(f"[{ts()}]  {feat_set_name.upper()}  |  {voting_name.upper()}")
    print(f"{'─'*55}")

    classes = sorted(y.unique().tolist())

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )

    # ── Manual CV (no joblib) ──
    print(f"[{ts()}]  Running {CV_FOLDS}-fold CV (manual loop)...")
    cv_scores = manual_cross_val_qwk(X_tr, y_tr,
                                     copy.deepcopy(voting_clf),
                                     n_splits=CV_FOLDS)
    cv_mean, cv_std = cv_scores.mean(), cv_scores.std()
    print(f"[{ts()}]  CV QWK: {cv_mean:.4f} ± {cv_std:.4f}")

    # ── Final fit ──
    print(f"[{ts()}]  Fitting final model...")
    final_pipe = build_pipeline(copy.deepcopy(voting_clf), y_tr)
    final_pipe.fit(X_tr, y_tr)

    print(f"[{ts()}]  Predicting on test set...")
    y_pred   = final_pipe.predict(X_te)
    qwk      = _qwk(y_te, y_pred)
    accuracy = (y_pred == y_te.values).mean()
    elapsed  = time.time() - t0

    print(f"[{ts()}]  Test QWK      : {qwk:.4f}")
    print(f"[{ts()}]  Test Accuracy : {accuracy:.4f}  ({elapsed/60:.1f} min total)")

    report = classification_report(
        y_te, y_pred, labels=classes,
        target_names=[f"Grade {c}" for c in classes],
        zero_division=0,
    )
    print(report)

    # Save outputs
    tag      = f"{feat_set_name}_{voting_name}"
    rpt_path = Path(OUTPUT_DIR) / f"classification_report_{tag}.txt"
    with open(rpt_path, "w") as f:
        f.write(f"Feature set: {feat_set_name} | Strategy: {voting_name}\n\n{report}")
    print(f"  [SAVED] Report → {rpt_path}")

    cm_path = Path(OUTPUT_DIR) / f"confusion_matrix_{tag}.png"
    plot_confusion_matrix(y_te, y_pred, classes,
                          f"{feat_set_name} | {voting_name}", cm_path)

    if voting_name == "soft_voting":
        y_prob   = final_pipe.predict_proba(X_te)
        roc_path = Path(OUTPUT_DIR) / f"roc_{tag}.png"
        plot_roc_curves(y_te, y_prob, classes,
                        f"ROC — {feat_set_name} | {voting_name}", roc_path)

    if qwk > best_tracker["qwk"]:
        best_tracker.update({"qwk": qwk, "pipeline": final_pipe, "name": tag})

    results_list.append({
        "feature_set":   feat_set_name,
        "strategy":      voting_name,
        "cv_qwk_mean":   round(cv_mean,  4),
        "cv_qwk_std":    round(cv_std,   4),
        "test_qwk":      round(qwk,      4),
        "test_accuracy": round(accuracy, 4),
        "time_min":      round(elapsed / 60, 2),
    })

    return final_pipe

# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

def main():
    total_start = time.time()
    print("=" * 60)
    print("  Diabetic Retinopathy — Ensemble Model (SMOTE + no joblib)")
    print("  Base  : Random Forest | LinearSVM | Logistic Regression")
    print("  Strat : Soft Voting | Hard Voting")
    print("  Feats : Union (220) | Intersection (7)")
    print(f"  Start : {ts()}")
    print("=" * 60)

    X_union, y_union = load_dataset(UNION_CSV,     "Union")
    X_inter, y_inter = load_dataset(INTERSECT_CSV, "Intersection")

    datasets    = {"union":        (X_union, y_union),
                   "intersection": (X_inter, y_inter)}

    base_models = build_base_models()
    soft_vc     = VotingClassifier(estimators=base_models, voting="soft")
    hard_vc     = VotingClassifier(estimators=base_models, voting="hard")
    voting_clfs = {"soft_voting": soft_vc, "hard_voting": hard_vc}

    results_list    = []
    best_tracker    = {"qwk": -1, "pipeline": None, "name": ""}
    union_soft_pipe = None

    for feat_name, (X, y) in datasets.items():
        for v_name, v_clf in voting_clfs.items():
            pipe = evaluate_combination(
                X, y, v_name, v_clf,
                feat_name, results_list, best_tracker
            )
            if feat_name == "union" and v_name == "soft_voting":
                union_soft_pipe = pipe

    # Feature importance plot
    if union_soft_pipe is not None:
        imp_path = Path(OUTPUT_DIR) / "feature_importance_plot.png"
        plot_rf_importance(union_soft_pipe, list(X_union.columns), imp_path)

    # Summary table
    summary = pd.DataFrame(results_list).sort_values("test_qwk", ascending=False)
    s_path  = Path(OUTPUT_DIR) / "results_summary.csv"
    summary.to_csv(s_path, index=False)

    total_min = (time.time() - total_start) / 60
    print(f"\n{'='*60}")
    print("  RESULTS SUMMARY  (ranked by Test QWK)")
    print(f"{'='*60}")
    print(summary.to_string(index=False))
    print(f"\n[SAVED] Summary    → {s_path}")

    best_path = Path(OUTPUT_DIR) / "best_model.pkl"
    with open(best_path, "wb") as f:
        pickle.dump(best_tracker["pipeline"], f)
    print(f"\n[BEST]  {best_tracker['name']}  |  QWK = {best_tracker['qwk']:.4f}")
    print(f"[SAVED] Best model → {best_path}")
    print(f"[DONE]  Total time : {total_min:.1f} min")
    print(f"        Outputs in : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
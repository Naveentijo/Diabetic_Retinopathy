"""
Diabetic Retinopathy — Model Comparison
========================================
Feature Selection : Union 220 features (Variance Threshold + SelectKBest +
                    Mutual Information + RF Importance)
Main Model        : Random Forest (Bagging algorithm)
Comparison Models : Decision Tree, KNN, Linear SVM, Logistic Regression
Imbalance Fix     : SMOTE
Metric            : QWK + Accuracy + Macro F1

Saves to OUTPUT_DIR:
  - classification_report_<model>.txt   per model
  - confusion_matrix_<model>.png        per model
  - qwk_comparison.png                  bar chart of all models
  - results_summary.csv                 full metrics table
"""

import os
import copy
import random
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

from sklearn.ensemble         import RandomForestClassifier
from sklearn.tree             import DecisionTreeClassifier
from sklearn.neighbors        import KNeighborsClassifier
from sklearn.svm              import LinearSVC
from sklearn.calibration      import CalibratedClassifierCV
from sklearn.linear_model     import LogisticRegression
from sklearn.preprocessing    import StandardScaler
from sklearn.model_selection  import StratifiedKFold, train_test_split
from sklearn.metrics          import (
    classification_report, confusion_matrix,
    cohen_kappa_score, f1_score, accuracy_score,
)
from imblearn.over_sampling   import SMOTE
from imblearn.pipeline        import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
UNION_CSV    = r"C:\Users\navee\Downloads\train.zip.001\features\ensemble_selected_features.csv"
OUTPUT_DIR   = r"C:\Users\navee\Downloads\train.zip.001\features\model_comparison_results"

RANDOM_STATE = 42
CV_FOLDS     = 3
TEST_SIZE    = 0.2

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def ts():
    return datetime.now().strftime("%H:%M:%S")

def sep(char="─", n=62):
    print(char * n)

def header(title):
    sep("═")
    print(f"  {title}")
    sep("═")

def section(title):
    print()
    sep()
    print(f"  {title}")
    sep()

def _qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")

def safe_smote(y_series):
    k = min(5, int(pd.Series(y_series).value_counts().min()) - 1)
    return SMOTE(random_state=RANDOM_STATE, k_neighbors=max(k, 1))

def build_pipe(model, y_ref):
    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote",  safe_smote(y_ref)),
        ("model",  copy.deepcopy(model)),
    ])

def safe_name(name):
    """Convert model name to a safe filename string."""
    return name.replace(" ", "_").replace("(", "").replace(")", "") \
               .replace("/", "").replace("★", "").replace(",", "").strip("_")

def ascii_bar(value, max_val=1.0, width=25):
    filled = int((value / max_val) * width) if max_val > 0 else 0
    return "█" * max(0, min(filled, width)) + "░" * (width - max(0, min(filled, width)))

# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────

def get_models():
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10,
        min_samples_split=4, max_features="log2",
        class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=1,
    )
    dt = DecisionTreeClassifier(
        max_depth=15, min_samples_split=4,
        class_weight="balanced", random_state=RANDOM_STATE,
    )
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=1)
    svm = CalibratedClassifierCV(
        LinearSVC(C=2.0, max_iter=2000, class_weight="balanced",
                  random_state=RANDOM_STATE),
        cv=3, method="sigmoid"
    )
    lr = LogisticRegression(
        C=5.0, max_iter=1000, class_weight="balanced",
        solver="lbfgs", multi_class="multinomial",
        random_state=RANDOM_STATE, n_jobs=1,
    )
    return {
        "Random Forest (Bagging) ★": (rf, "Bagging"),
        "Decision Tree":             (dt, "Tree"),
        "K-Nearest Neighbours":      (knn, "Instance"),
        "Linear SVM":                (svm, "SVM"),
        "Logistic Regression":       (lr, "Linear"),
    }

# ─────────────────────────────────────────────
# MANUAL CV (no joblib)
# ─────────────────────────────────────────────

def manual_cv(X_arr, y_arr, model, n_splits=3):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=RANDOM_STATE)
    qwk_scores, acc_scores, f1_scores = [], [], []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_arr, y_arr), 1):
        print(f"    [{ts()}] Fold {fold}/{n_splits}...", end=" ", flush=True)
        t0 = time.time()
        pipe = build_pipe(model, pd.Series(y_arr[tr_idx]))
        pipe.fit(X_arr[tr_idx], y_arr[tr_idx])
        y_pred = pipe.predict(X_arr[va_idx])
        q = _qwk(y_arr[va_idx], y_pred)
        qwk_scores.append(q)
        acc_scores.append(accuracy_score(y_arr[va_idx], y_pred))
        f1_scores.append(f1_score(y_arr[va_idx], y_pred,
                                   average="macro", zero_division=0))
        print(f"QWK={q:.4f} ({time.time()-t0:.0f}s)")
    return (np.mean(qwk_scores), np.std(qwk_scores),
            np.mean(acc_scores), np.mean(f1_scores))

# ─────────────────────────────────────────────
# SAVE: Classification Report
# ─────────────────────────────────────────────

def save_classification_report(y_true, y_pred, classes, model_name,
                                cv_qwk, cv_std, test_qwk, test_acc, test_f1):
    report = classification_report(
        y_true, y_pred, labels=classes,
        target_names=[f"Grade {c}" for c in classes],
        zero_division=0,
    )
    fname = Path(OUTPUT_DIR) / f"classification_report_{safe_name(model_name)}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"Model          : {model_name}\n")
        f.write(f"Feature Set    : Union (220 features — post feature selection)\n")
        f.write(f"Imbalance Fix  : SMOTE\n")
        f.write(f"CV ({CV_FOLDS}-fold) QWK : {cv_qwk:.4f} ± {cv_std:.4f}\n")
        f.write(f"Test QWK       : {test_qwk:.4f}\n")
        f.write(f"Test Accuracy  : {test_acc:.4f}\n")
        f.write(f"Test Macro F1  : {test_f1:.4f}\n")
        f.write(f"\n{report}")
    print(f"  [SAVED] Classification report → {fname.name}")

# ─────────────────────────────────────────────
# SAVE: Confusion Matrix
# ─────────────────────────────────────────────

def save_confusion_matrix(y_true, y_pred, classes, model_name, test_qwk):
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    # Recall per class for annotation
    recall = np.diag(cm) / cm.sum(axis=1).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name}\nTest QWK = {test_qwk:.4f}", fontsize=13, fontweight="bold")

    # Left: raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=[f"G{c}" for c in classes],
                yticklabels=[f"G{c}" for c in classes])
    axes[0].set_title("Confusion Matrix (counts)")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Right: normalised (recall per row)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1],
                xticklabels=[f"G{c}" for c in classes],
                yticklabels=[f"G{c}" for c in classes],
                vmin=0, vmax=1)
    axes[1].set_title("Normalised (row = recall)")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.tight_layout()
    fname = Path(OUTPUT_DIR) / f"confusion_matrix_{safe_name(model_name)}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Confusion matrix      → {fname.name}")

# ─────────────────────────────────────────────
# SAVE: QWK Comparison Bar Chart
# ─────────────────────────────────────────────

def save_qwk_comparison(results):
    results_sorted = sorted(results, key=lambda x: x["test_qwk"], reverse=True)
    names  = [r["name"].replace(" ★", "") for r in results_sorted]
    test_q = [r["test_qwk"] for r in results_sorted]
    cv_q   = [r["cv_qwk"]   for r in results_sorted]
    colors = ["#2ecc71" if "Random Forest" in n else "#3498db" for n in names]

    x = np.arange(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))
    bars1 = ax.bar(x - w/2, cv_q,   w, label="CV QWK (3-fold)", color="#95a5a6", edgecolor="black")
    bars2 = ax.bar(x + w/2, test_q, w, label="Test QWK",        color=colors,    edgecolor="black")

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=10)
    ax.set_ylabel("Quadratic Weighted Kappa (QWK)")
    ax.set_title("Model Comparison — CV QWK vs Test QWK\n(Green = Random Forest / Bagging model)",
                 fontsize=12)
    ax.legend()
    ax.set_ylim(0, max(test_q + cv_q) * 1.25)
    ax.axhline(0, color="black", linewidth=0.8)

    plt.tight_layout()
    fname = Path(OUTPUT_DIR) / "qwk_comparison.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] QWK comparison chart  → {fname.name}")


# ─────────────────────────────────────────────
# SAVE: Summary CSV
# ─────────────────────────────────────────────

def save_summary_csv(results):
    df = pd.DataFrame(results).sort_values("test_qwk", ascending=False)
    df = df[["name", "type", "cv_qwk", "cv_std", "test_qwk", "accuracy", "macro_f1"]]
    df.columns = ["Model", "Type", "CV_QWK", "CV_Std", "Test_QWK", "Accuracy", "Macro_F1"]
    fname = Path(OUTPUT_DIR) / "results_summary.csv"
    df.to_csv(fname, index=False)
    print(f"  [SAVED] Results summary CSV   → {fname.name}")
    return df

# ─────────────────────────────────────────────
# TERMINAL DISPLAY
# ─────────────────────────────────────────────

def display_summary_table(results):
    section("FINAL COMPARISON TABLE")
    print(f"  {'Model':<35} {'CV QWK':>8} {'±':>6} {'Test QWK':>10} {'Accuracy':>10} {'Macro F1':>10}  Type")
    print(f"  {'─'*35} {'─'*8} {'─'*6} {'─'*10} {'─'*10} {'─'*10}  ────────")
    best_qwk = max(r["test_qwk"] for r in results)
    for r in sorted(results, key=lambda x: x["test_qwk"], reverse=True):
        flag = " ◄ BEST" if r["test_qwk"] == best_qwk else ""
        print(f"  {r['name']:<35} {r['cv_qwk']:>8.4f} {r['cv_std']:>6.4f} "
              f"{r['test_qwk']:>10.4f} {r['accuracy']:>10.4f} "
              f"{r['macro_f1']:>10.4f}  {r['type']}{flag}")

    section("TEST QWK BAR CHART")
    max_q = best_qwk + 0.01
    for r in sorted(results, key=lambda x: x["test_qwk"], reverse=True):
        bar  = ascii_bar(r["test_qwk"], max_q, 28)
        flag = " ★" if "Random Forest" in r["name"] else ""
        print(f"  {r['name']:<35} {r['test_qwk']:.4f}  {bar}{flag}")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    total_start = time.time()

    header("Diabetic Retinopathy Detection — Model Comparison")
    print(f"  Feature Selection : Union of 4 methods → 220 features")
    print(f"  Main Model        : Random Forest (Bagging)")
    print(f"  Comparison Models : Decision Tree, KNN, Linear SVM, Logistic Regression")
    print(f"  Imbalance Fix     : SMOTE")
    print(f"  Output folder     : {OUTPUT_DIR}")
    print(f"  Start             : {ts()}")

    # Load
    print(f"\n[{ts()}] Loading dataset...")
    df = pd.read_csv(UNION_CSV)
    y  = df["level"].astype(int)
    X  = df.drop(columns=["level"])
    classes = sorted(y.unique().tolist())
    print(f"  Samples  : {X.shape[0]}")
    print(f"  Features : {X.shape[1]}")
    print(f"  Classes  : { {int(k): int(v) for k,v in y.value_counts().sort_index().items()} }")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )
    X_tr_arr = X_tr.values;  y_tr_arr = y_tr.values

    models  = get_models()
    results = []

    for name, (model, mtype) in models.items():
        section(f"Model: {name}  [{mtype}]")

        # CV
        print(f"[{ts()}]  Running {CV_FOLDS}-fold CV...")
        t0 = time.time()
        cv_qwk, cv_std, cv_acc, cv_f1 = manual_cv(
            X_tr_arr, y_tr_arr, model, n_splits=CV_FOLDS
        )
        print(f"[{ts()}]  CV QWK : {cv_qwk:.4f} ± {cv_std:.4f}")

        # Final fit
        print(f"[{ts()}]  Fitting final model on full train split...")
        final_pipe = build_pipe(model, y_tr)
        final_pipe.fit(X_tr_arr, y_tr_arr)

        # Test evaluation
        print(f"[{ts()}]  Evaluating on test set...")
        y_pred   = final_pipe.predict(X_te.values)
        test_qwk = _qwk(y_te, y_pred)
        test_acc = accuracy_score(y_te, y_pred)
        test_f1  = f1_score(y_te, y_pred, average="macro", zero_division=0)
        elapsed  = time.time() - t0

        print(f"\n  Test QWK      : {test_qwk:.4f}")
        print(f"  Test Accuracy : {test_acc:.4f}")
        print(f"  Test Macro F1 : {test_f1:.4f}")
        print(f"  Total time    : {elapsed/60:.1f} min")
        print()
        print(classification_report(
            y_te, y_pred, labels=classes,
            target_names=[f"Grade {c}" for c in classes],
            zero_division=0,
        ))

        # Save outputs
        save_classification_report(y_te, y_pred, classes, name,
                                   cv_qwk, cv_std, test_qwk, test_acc, test_f1)
        save_confusion_matrix(y_te, y_pred, classes, name, test_qwk)

        results.append({
            "name":     name,
            "type":     mtype,
            "cv_qwk":   round(cv_qwk,   4),
            "cv_std":   round(cv_std,    4),
            "test_qwk": round(test_qwk,  4),
            "accuracy": round(test_acc,  4),
            "macro_f1": round(test_f1,   4),
        })

    # Final saves
    print()
    save_qwk_comparison(results)
    summary_df = save_summary_csv(results)

    # Terminal summary
    display_summary_table(results)

    total_min = (time.time() - total_start) / 60
    sep("═")
    print(f"  All files saved to : {OUTPUT_DIR}")
    print(f"  Total runtime      : {total_min:.1f} min")
    sep("═")


if __name__ == "__main__":
    main()
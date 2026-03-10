"""
Feature Selection Impact Analysis
===================================
Answers: "Did feature selection actually help?"

Compares Random Forest on 3 datasets:
  1. Raw features      — all ~2357 features, no selection
  2. Union features    — 220 features (any of 4 methods selected it)
  3. Intersection      — 7 features  (all 4 methods agreed)

Same model, same SMOTE, same CV, same test split — only the features change.
Saves confusion matrix PNGs + summary CSV + prints full terminal report.
"""

import os
import copy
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

from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics         import (
    classification_report, confusion_matrix,
    cohen_kappa_score, f1_score, accuracy_score,
)
from imblearn.over_sampling  import SMOTE
from imblearn.pipeline       import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RAW_CSV          = r"C:\Users\navee\Downloads\train.zip.001\features\raw_features.csv"
UNION_CSV        = r"C:\Users\navee\Downloads\train.zip.001\features\ensemble_selected_features.csv"
INTERSECT_CSV    = r"C:\Users\navee\Downloads\train.zip.001\features\intersection_selected_features.csv"
OUTPUT_DIR       = r"C:\Users\navee\Downloads\train.zip.001\features\feature_selection_impact"

RANDOM_STATE     = 42
CV_FOLDS         = 3
TEST_SIZE        = 0.2

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def ts():
    return datetime.now().strftime("%H:%M:%S")

def sep(char="─", n=65):
    print(char * n)

def header(t):
    sep("═"); print(f"  {t}"); sep("═")

def section(t):
    print(); sep(); print(f"  {t}"); sep()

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

def ascii_bar(value, max_val=1.0, width=28):
    filled = int((value / max_val) * width) if max_val > 0 else 0
    filled = max(0, min(filled, width))
    return "█" * filled + "░" * (width - filled)

# ─────────────────────────────────────────────
# RANDOM FOREST (best params from tuning)
# ─────────────────────────────────────────────

def get_rf():
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=4,
        max_features="log2",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

# ─────────────────────────────────────────────
# MANUAL CV
# ─────────────────────────────────────────────

def manual_cv(X_arr, y_arr, model, n_splits=3):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=RANDOM_STATE)
    scores = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_arr, y_arr), 1):
        print(f"    [{ts()}] Fold {fold}/{n_splits}...", end=" ", flush=True)
        t0   = time.time()
        pipe = build_pipe(model, pd.Series(y_arr[tr_idx]))
        pipe.fit(X_arr[tr_idx], y_arr[tr_idx])
        q    = _qwk(y_arr[va_idx], pipe.predict(X_arr[va_idx]))
        scores.append(q)
        print(f"QWK={q:.4f}  ({time.time()-t0:.0f}s)")
    return float(np.mean(scores)), float(np.std(scores))

# ─────────────────────────────────────────────
# SAVE: Side-by-side Confusion Matrices
# ─────────────────────────────────────────────

def save_confusion_matrix(y_true, y_pred, classes, label, qwk):
    cm      = confusion_matrix(y_true, y_pred, labels=classes)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Random Forest — {label}\nTest QWK = {qwk:.4f}",
                 fontsize=13, fontweight="bold")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=[f"G{c}" for c in classes],
                yticklabels=[f"G{c}" for c in classes])
    axes[0].set_title("Counts"); axes[0].set_ylabel("True"); axes[0].set_xlabel("Predicted")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                ax=axes[1], vmin=0, vmax=1,
                xticklabels=[f"G{c}" for c in classes],
                yticklabels=[f"G{c}" for c in classes])
    axes[1].set_title("Normalised (row = recall)")
    axes[1].set_ylabel("True"); axes[1].set_xlabel("Predicted")

    plt.tight_layout()
    fname = Path(OUTPUT_DIR) / f"confusion_matrix_{label.replace(' ','_')}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Confusion matrix → {fname.name}")

# ─────────────────────────────────────────────
# SAVE: 3-way QWK Comparison Chart
# ─────────────────────────────────────────────

def save_comparison_chart(results):
    labels   = [r["label"] for r in results]
    n_feats  = [r["n_features"] for r in results]
    cv_qwk   = [r["cv_qwk"]   for r in results]
    test_qwk = [r["test_qwk"] for r in results]
    accuracy = [r["accuracy"] for r in results]

    x  = np.arange(len(labels))
    w  = 0.25
    colors_cv   = ["#95a5a6"] * 3
    colors_test = ["#e74c3c", "#2ecc71", "#3498db"]   # red=raw, green=union, blue=intersect

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Feature Selection Impact — Random Forest (Bagging)",
                 fontsize=13, fontweight="bold")

    # ── Left: QWK comparison ──
    b1 = axes[0].bar(x - w/2, cv_qwk,   w, label="CV QWK",   color=colors_cv,   edgecolor="black")
    b2 = axes[0].bar(x + w/2, test_qwk, w, label="Test QWK", color=colors_test, edgecolor="black")
    for bar in list(b1) + list(b2):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.002,
                     f"{bar.get_height():.4f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    xlabels = [f"{l}\n({n} features)" for l, n in zip(labels, n_feats)]
    axes[0].set_xticklabels(xlabels, fontsize=9)
    axes[0].set_ylabel("Quadratic Weighted Kappa (QWK)")
    axes[0].set_title("CV QWK vs Test QWK")
    axes[0].legend()
    axes[0].set_ylim(0, max(cv_qwk + test_qwk) * 1.3)

    # ── Right: Features vs QWK scatter ──
    colors_scatter = ["#e74c3c", "#2ecc71", "#3498db"]
    for i, r in enumerate(results):
        axes[1].scatter(r["n_features"], r["test_qwk"],
                        s=200, color=colors_scatter[i],
                        label=r["label"], zorder=5, edgecolors="black")
        axes[1].annotate(f"  {r['label']}\n  QWK={r['test_qwk']:.4f}",
                         (r["n_features"], r["test_qwk"]),
                         fontsize=8)
    axes[1].set_xlabel("Number of Features")
    axes[1].set_ylabel("Test QWK")
    axes[1].set_title("Features Used vs Performance")
    axes[1].legend(fontsize=8)
    axes[1].set_xscale("log")   # log scale since raw has ~2357 vs 7

    plt.tight_layout()
    fname = Path(OUTPUT_DIR) / "feature_selection_impact.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Impact chart     → {fname.name}")

# ─────────────────────────────────────────────
# SAVE: Per-class Recall Comparison Chart
# ─────────────────────────────────────────────

def save_recall_chart(recall_data, classes, results):
    fig, ax = plt.subplots(figsize=(10, 5))
    x   = np.arange(len(classes))
    w   = 0.25
    colors = ["#e74c3c", "#2ecc71", "#3498db"]

    for i, (r, recalls) in enumerate(zip(results, recall_data)):
        offset = (i - 1) * w
        bars   = ax.bar(x + offset, recalls, w,
                        label=f"{r['label']} ({r['n_features']} feats)",
                        color=colors[i], edgecolor="black", alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{bar.get_height():.0%}",
                    ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Grade {c}" for c in classes])
    ax.set_ylabel("Recall")
    ax.set_title("Per-Class Recall — Raw vs Union vs Intersection Features\n(Higher = model correctly identifies that grade more often)")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.axhline(0.2, color="gray", linestyle="--", linewidth=0.8,
               label="Random baseline (20%)")

    plt.tight_layout()
    fname = Path(OUTPUT_DIR) / "per_class_recall_comparison.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Recall chart     → {fname.name}")

# ─────────────────────────────────────────────
# SAVE: Summary CSV
# ─────────────────────────────────────────────

def save_summary(results):
    df = pd.DataFrame(results)
    df = df[["label", "n_features", "cv_qwk", "cv_std",
             "test_qwk", "accuracy", "macro_f1"]]
    df.columns = ["Dataset", "N_Features", "CV_QWK", "CV_Std",
                  "Test_QWK", "Accuracy", "Macro_F1"]
    fname = Path(OUTPUT_DIR) / "feature_selection_impact_summary.csv"
    df.to_csv(fname, index=False)
    print(f"  [SAVED] Summary CSV      → {fname.name}")

# ─────────────────────────────────────────────
# RUN ONE DATASET
# ─────────────────────────────────────────────

def run_dataset(label, csv_path, X_tr, y_tr, X_te, y_te, classes,
                feature_cols=None):
    """
    feature_cols: if not None, subset X_tr/X_te to these columns.
    Used so raw_features.csv columns are filtered to match union/intersection.
    """
    section(f"Dataset: {label}")

    if feature_cols is not None:
        # Only keep columns that exist in this CSV
        available = [c for c in feature_cols if c in X_tr.columns]
        X_tr_use = X_tr[available]
        X_te_use = X_te[available]
    else:
        X_tr_use = X_tr
        X_te_use = X_te

    n_feats = X_tr_use.shape[1]
    print(f"  Features : {n_feats}")
    print(f"  Samples  : {X_tr_use.shape[0]} train | {X_te_use.shape[0]} test")

    model = get_rf()

    # CV
    print(f"\n[{ts()}]  Running {CV_FOLDS}-fold CV...")
    t0 = time.time()
    cv_qwk, cv_std = manual_cv(X_tr_use.values, y_tr.values,
                                model, n_splits=CV_FOLDS)
    print(f"[{ts()}]  CV QWK : {cv_qwk:.4f} ± {cv_std:.4f}")

    # Final fit
    print(f"[{ts()}]  Fitting final model...")
    pipe = build_pipe(model, y_tr)
    pipe.fit(X_tr_use.values, y_tr.values)

    print(f"[{ts()}]  Evaluating on test set...")
    y_pred   = pipe.predict(X_te_use.values)
    test_qwk = _qwk(y_te, y_pred)
    test_acc = accuracy_score(y_te, y_pred)
    test_f1  = f1_score(y_te, y_pred, average="macro", zero_division=0)
    elapsed  = time.time() - t0

    print(f"\n  Test QWK      : {test_qwk:.4f}")
    print(f"  Test Accuracy : {test_acc:.4f}")
    print(f"  Macro F1      : {test_f1:.4f}")
    print(f"  Time          : {elapsed/60:.1f} min\n")
    print(classification_report(y_te, y_pred, labels=classes,
                                 target_names=[f"Grade {c}" for c in classes],
                                 zero_division=0))

    # Per-class recall from confusion matrix
    cm     = confusion_matrix(y_te, y_pred, labels=classes)
    recall = (np.diag(cm) / cm.sum(axis=1).clip(min=1)).tolist()

    save_confusion_matrix(y_te, y_pred, classes, label, test_qwk)

    return {
        "label":      label,
        "n_features": n_feats,
        "cv_qwk":     round(cv_qwk,   4),
        "cv_std":     round(cv_std,    4),
        "test_qwk":   round(test_qwk,  4),
        "accuracy":   round(test_acc,  4),
        "macro_f1":   round(test_f1,   4),
        "recall":     recall,
    }

# ─────────────────────────────────────────────
# TERMINAL SUMMARY
# ─────────────────────────────────────────────

def display_final_summary(results, classes):
    section("FEATURE SELECTION IMPACT — FINAL COMPARISON")

    # Table
    print(f"  {'Dataset':<30} {'Features':>10} {'CV QWK':>9} {'Test QWK':>10} "
          f"{'Accuracy':>10} {'Macro F1':>10}")
    print(f"  {'─'*30} {'─'*10} {'─'*9} {'─'*10} {'─'*10} {'─'*10}")

    best_qwk = max(r["test_qwk"] for r in results)
    for r in results:
        flag = "  ◄ BEST" if r["test_qwk"] == best_qwk else ""
        print(f"  {r['label']:<30} {r['n_features']:>10} {r['cv_qwk']:>9.4f} "
              f"{r['test_qwk']:>10.4f} {r['accuracy']:>10.4f} "
              f"{r['macro_f1']:>10.4f}{flag}")

    # QWK bar chart
    print(f"\n  Test QWK Comparison:")
    max_q = best_qwk + 0.01
    for r in results:
        bar = ascii_bar(r["test_qwk"], max_q)
        print(f"  {r['label']:<30} {r['test_qwk']:.4f}  {bar}  ({r['n_features']} features)")

    # Per-class recall table
    print(f"\n  Per-class Recall Comparison:")
    print(f"  {'Grade':<10}" +
          "".join(f"{r['label']:>28}" for r in results))
    print(f"  {'─'*10}" + "─"*28*len(results))
    for i, cls in enumerate(classes):
        row = f"  Grade {cls:<4}"
        for r in results:
            rec = r["recall"][i]
            row += f"{rec:>20.1%}  {'▲' if rec == max(rr['recall'][i] for rr in results) else ' '}      "
        print(row)

    # Verdict
    section("VERDICT — Did Feature Selection Help?")
    raw_r    = next(r for r in results if r["label"] == "Raw (no selection)")
    union_r  = next(r for r in results if r["label"] == "Union (220 features)")
    inter_r  = next(r for r in results if r["label"] == "Intersection (7 features)")

    diff_union = union_r["test_qwk"] - raw_r["test_qwk"]
    diff_inter = inter_r["test_qwk"] - raw_r["test_qwk"]

    print(f"  Raw → Union  : {raw_r['test_qwk']:.4f} → {union_r['test_qwk']:.4f}"
          f"  ({'▲ +' if diff_union >= 0 else '▼ '}{abs(diff_union):.4f})")
    print(f"  Raw → Inter  : {raw_r['test_qwk']:.4f} → {inter_r['test_qwk']:.4f}"
          f"  ({'▲ +' if diff_inter >= 0 else '▼ '}{abs(diff_inter):.4f})")
    print()

    if diff_union > 0.005:
        print("  ✓ Union feature selection IMPROVED performance.")
        print("    Removing noisy/redundant features helped the RF focus on")
        print("    the most discriminative signals.")
    elif abs(diff_union) <= 0.005:
        print("  ~ Union feature selection had MINIMAL impact on QWK.")
        print("    RF is naturally robust to irrelevant features (it selects")
        print("    features internally at each split), so explicit selection")
        print("    neither helped nor hurt significantly.")
    else:
        print("  ✗ Union feature selection slightly REDUCED performance.")
        print("    Some useful features may have been discarded.")

    print()
    if diff_inter < -0.01:
        print("  ✗ Intersection (7 features) HURT performance significantly.")
        print("    Only 7 features is too few — critical information was lost.")
    else:
        print("  ~ Intersection (7 features) performed comparably with far fewer features.")

    print()
    print("  Feature counts: Raw ~2357 → Union 220 → Intersection 7")
    print("  Training time : Raw is slowest (more features = slower RF splits)")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    total_start = time.time()
    header("Feature Selection Impact Analysis — Random Forest (Bagging)")
    print("  Compares RF performance on:")
    print("    1. Raw features     (~2357 — no selection)")
    print("    2. Union features   (220  — any of 4 methods)")
    print("    3. Intersection     (7    — all 4 methods agreed)")
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Start         : {ts()}")

    # ── Load all three datasets ──
    print(f"\n[{ts()}] Loading datasets...")

    df_raw   = pd.read_csv(RAW_CSV)
    df_union = pd.read_csv(UNION_CSV)
    df_inter = pd.read_csv(INTERSECT_CSV)

    # All three share the same samples — use union split indices for consistency
    y_union = df_union["level"].astype(int)
    X_union = df_union.drop(columns=["level"])

    # Get split indices from union (same rows in all CSVs)
    X_tr_u, X_te_u, y_tr, y_te = train_test_split(
        X_union, y_union, test_size=TEST_SIZE,
        stratify=y_union, random_state=RANDOM_STATE
    )
    train_idx = X_tr_u.index
    test_idx  = X_te_u.index
    classes   = sorted(y_union.unique().tolist())

    # Raw
    y_raw = df_raw["level"].astype(int)
    X_raw = df_raw.drop(columns=["level"])
    X_tr_raw = X_raw.loc[train_idx]
    X_te_raw = X_raw.loc[test_idx]

    # Intersection
    y_inter = df_inter["level"].astype(int)
    X_inter = df_inter.drop(columns=["level"])
    X_tr_int = X_inter.loc[train_idx]
    X_te_int = X_inter.loc[test_idx]

    print(f"  Raw features      : {X_raw.shape[1]}")
    print(f"  Union features    : {X_union.shape[1]}")
    print(f"  Intersection feats: {X_inter.shape[1]}")
    print(f"  Train/Test split  : {len(train_idx)}/{len(test_idx)} samples")
    print(f"  Class dist        : { {int(k): int(v) for k,v in y_union.value_counts().sort_index().items()} }")

    results     = []
    recall_data = []

    # ── Run each dataset ──
    r1 = run_dataset("Raw (no selection)", RAW_CSV,
                     X_tr_raw, y_tr, X_te_raw, y_te, classes)
    results.append(r1); recall_data.append(r1["recall"])

    r2 = run_dataset("Union (220 features)", UNION_CSV,
                     X_tr_u, y_tr, X_te_u, y_te, classes)
    results.append(r2); recall_data.append(r2["recall"])

    r3 = run_dataset("Intersection (7 features)", INTERSECT_CSV,
                     X_tr_int, y_tr, X_te_int, y_te, classes)
    results.append(r3); recall_data.append(r3["recall"])

    # ── Save all outputs ──
    section("Saving Outputs")
    save_comparison_chart(results)
    save_recall_chart(recall_data, classes, results)
    save_summary(results)

    # ── Terminal summary ──
    display_final_summary(results, classes)

    total_min = (time.time() - total_start) / 60
    sep("═")
    print(f"  All files saved to : {OUTPUT_DIR}")
    print(f"  Total runtime      : {total_min:.1f} min")
    sep("═")


if __name__ == "__main__":
    main()

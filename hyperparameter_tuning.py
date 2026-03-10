"""
Hyperparameter Tuning for Diabetic Retinopathy Ensemble
========================================================
Tunes each base model via manual random search (no joblib — Python 3.14 safe).
All results displayed in the terminal — no files saved.

Strategy:
  1. Tune RF, LinearSVC, LR individually on union feature set
  2. Build best soft-voting ensemble from tuned models
  3. Display full comparison: baseline vs tuned
"""

import os
import copy
import random
import warnings
import time
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.ensemble        import RandomForestClassifier, VotingClassifier
from sklearn.svm             import LinearSVC
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.linear_model    import LogisticRegression
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics         import classification_report, cohen_kappa_score
from imblearn.over_sampling  import SMOTE
from imblearn.pipeline       import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
UNION_CSV    = r"C:\Users\navee\Downloads\train.zip.001\features\ensemble_selected_features.csv"

RANDOM_STATE = 42
CV_FOLDS     = 3
TEST_SIZE    = 0.2
N_ITER_RF    = 8
N_ITER_SVM   = 6
N_ITER_LR    = 6
BASELINE_QWK = 0.1348   # from previous run

# ─────────────────────────────────────────────
# DISPLAY HELPERS
# ─────────────────────────────────────────────

def ts():
    return datetime.now().strftime("%H:%M:%S")

def sep(char="─", n=60):
    print(char * n)

def header(title):
    sep("═")
    print(f"  {title}")
    sep("═")

def section(title):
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
        ("model",  model),
    ])

def manual_cv_qwk(X_arr, y_arr, model, n_splits=3):
    skf    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for train_idx, val_idx in skf.split(X_arr, y_arr):
        X_tr, y_tr = X_arr[train_idx], y_arr[train_idx]
        X_va, y_va = X_arr[val_idx],   y_arr[val_idx]
        pipe = build_pipe(copy.deepcopy(model), pd.Series(y_tr))
        pipe.fit(X_tr, y_tr)
        scores.append(_qwk(y_va, pipe.predict(X_va)))
    return float(np.mean(scores))

# ─────────────────────────────────────────────
# DISPLAY: ASCII BAR CHART
# ─────────────────────────────────────────────

def ascii_bar(value, max_value, width=30):
    filled = int((value / max_value) * width) if max_value > 0 else 0
    return "█" * filled + "░" * (width - filled)

def display_tuning_results(model_name, rows, best_params, best_score):
    section(f"{model_name} — Tuning Results")
    max_qwk = max(r["qwk"] for r in rows)

    print(f"  {'Config':<8} {'QWK':>7}  {'Bar':<32}  Params")
    print(f"  {'──────':<8} {'───':>7}  {'───':<32}  ──────")
    for r in rows:
        bar   = ascii_bar(r["qwk"], max_qwk)
        flag  = " ◄ BEST" if abs(r["qwk"] - best_score) < 1e-6 else ""
        params_str = "  ".join(f"{k}={v}" for k, v in r["params"].items())
        print(f"  {r['config']:<8} {r['qwk']:>7.4f}  {bar:<32}  {params_str}{flag}")

    print(f"\n  ✓ Best QWK : {best_score:.4f}")
    print(f"  ✓ Best params: {best_params}")

# ─────────────────────────────────────────────
# DISPLAY: CONFUSION MATRIX (ASCII)
# ─────────────────────────────────────────────

def display_confusion_matrix(y_true, y_pred, classes):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    col_w = 8

    print(f"\n  Confusion Matrix (rows=True, cols=Predicted):\n")
    header_row = " " * 12 + "".join(f"{'G'+str(c):>{col_w}}" for c in classes)
    print(f"  {header_row}")
    print(f"  {' ' * 12}" + "─" * (col_w * len(classes)))

    for i, cls in enumerate(classes):
        row_label = f"  True G{cls:<4} │"
        row_vals  = ""
        for j, val in enumerate(cm[i]):
            marker = " ◄" if i == j else "  "
            row_vals += f"{val:>{col_w-2}}{marker}"
        print(row_label + row_vals)

    # Per-class recall on diagonal
    print(f"\n  Per-class Recall:")
    for i, cls in enumerate(classes):
        total  = cm[i].sum()
        recall = cm[i][i] / total if total > 0 else 0
        bar    = ascii_bar(recall, 1.0, width=20)
        print(f"    Grade {cls}: {bar} {recall:.2%}  ({cm[i][i]}/{total})")

# ─────────────────────────────────────────────
# DISPLAY: QWK COMPARISON
# ─────────────────────────────────────────────

def display_qwk_comparison(baseline, tuned):
    section("Baseline vs Tuned — QWK Comparison")
    max_v = max(baseline, tuned, 0.01)
    improvement = tuned - baseline
    direction   = "▲ improved" if improvement > 0 else "▼ no improvement"

    print(f"  {'Baseline':<28} {baseline:.4f}  {ascii_bar(baseline, max_v)}")
    print(f"  {'Tuned Ensemble':<28} {tuned:.4f}  {ascii_bar(tuned, max_v)}")
    print(f"\n  Change : {improvement:+.4f}  ({direction})")

# ─────────────────────────────────────────────
# DISPLAY: FULL RESULTS TABLE
# ─────────────────────────────────────────────

def display_results_table(results):
    section("Full Results Summary")
    cols = ["Model/Config", "CV QWK", "Test QWK", "Accuracy"]
    widths = [35, 10, 10, 10]
    header_str = "  " + "".join(f"{c:<{w}}" for c, w in zip(cols, widths))
    print(header_str)
    print("  " + "─" * sum(widths))
    for r in results:
        print("  " + "".join(f"{str(v):<{w}}" for v, w in zip(r, widths)))

# ─────────────────────────────────────────────
# MODEL FACTORIES
# ─────────────────────────────────────────────

def make_rf(params):
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, **params)

def make_svm(params):
    lsvc = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE,
                     C=params["C"], max_iter=2000)
    return CalibratedClassifierCV(lsvc, cv=3, method="sigmoid")

def make_lr(params):
    return LogisticRegression(
        class_weight="balanced", multi_class="multinomial",
        random_state=RANDOM_STATE, n_jobs=1,
        solver="lbfgs", max_iter=1000, C=params["C"]
    )

# ─────────────────────────────────────────────
# PARAM GRIDS
# ─────────────────────────────────────────────

def rf_param_grid():
    return [{"n_estimators":    random.choice([100, 150, 200, 300]),
             "max_depth":       random.choice([10, 20, 30, None]),
             "min_samples_split": random.choice([2, 4, 6, 8]),
             "max_features":    random.choice(["sqrt", "log2", 0.3, 0.5]),
             "class_weight":    random.choice(["balanced", "balanced_subsample"])}
            for _ in range(N_ITER_RF)]

def svm_param_grid():
    return [{"C": random.choice([0.01, 0.05, 0.1, 0.5, 1.0, 2.0])}
            for _ in range(N_ITER_SVM)]

def lr_param_grid():
    return [{"C": random.choice([0.01, 0.1, 0.5, 1.0, 2.0, 5.0])}
            for _ in range(N_ITER_LR)]

# ─────────────────────────────────────────────
# TUNE ONE MODEL
# ─────────────────────────────────────────────

def tune_model(name, model_fn, param_grids, X_arr, y_arr):
    print(f"\n[{ts()}]  Tuning {name}  ({len(param_grids)} configs × {CV_FOLDS} folds)...")
    best_score  = -np.inf
    best_params = None
    rows        = []

    for i, params in enumerate(param_grids, 1):
        t0    = time.time()
        model = model_fn(params)
        score = manual_cv_qwk(X_arr, y_arr, model, n_splits=CV_FOLDS)
        elapsed = time.time() - t0
        flag  = " ◄ best so far" if score > best_score else ""
        print(f"  [{ts()}] Config {i:2d}/{len(param_grids)}  QWK={score:.4f}  ({elapsed:.0f}s){flag}")
        rows.append({"config": i, "qwk": score, "params": params})
        if score > best_score:
            best_score  = score
            best_params = params

    display_tuning_results(name, rows, best_params, best_score)
    return best_params, best_score

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    total_start = time.time()
    header("Diabetic Retinopathy — Hyperparameter Tuning")
    print(f"  Models : Random Forest | LinearSVM | Logistic Regression")
    print(f"  Configs: RF={N_ITER_RF} | SVM={N_ITER_SVM} | LR={N_ITER_LR}")
    print(f"  CV     : {CV_FOLDS}-fold | Test size: {TEST_SIZE}")
    print(f"  Start  : {ts()}")

    # Load data
    print(f"\n[{ts()}] Loading union feature set...")
    df = pd.read_csv(UNION_CSV)
    y  = df["level"].astype(int)
    X  = df.drop(columns=["level"])
    print(f"  {X.shape[0]} samples | {X.shape[1]} features")
    print(f"  Class dist: { {int(k): int(v) for k,v in y.value_counts().sort_index().items()} }")
    print(f"  Baseline Test QWK (previous run): {BASELINE_QWK}")

    classes = sorted(y.unique().tolist())
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_tr_arr = X_tr.values;  y_tr_arr = y_tr.values

    # Tune each model
    rf_params,  rf_score  = tune_model("Random Forest",       make_rf,  rf_param_grid(),  X_tr_arr, y_tr_arr)
    svm_params, svm_score = tune_model("LinearSVC",           make_svm, svm_param_grid(), X_tr_arr, y_tr_arr)
    lr_params,  lr_score  = tune_model("Logistic Regression", make_lr,  lr_param_grid(),  X_tr_arr, y_tr_arr)

    # Build tuned ensemble
    section("Building Tuned Soft-Voting Ensemble")
    print(f"  RF  best params : {rf_params}")
    print(f"  SVM best params : {svm_params}")
    print(f"  LR  best params : {lr_params}")

    tuned_vc = VotingClassifier(
        estimators=[
            ("RandomForest",       make_rf(rf_params)),
            ("SVM",                make_svm(svm_params)),
            ("LogisticRegression", make_lr(lr_params)),
        ],
        voting="soft",
    )
    tuned_pipe = build_pipe(tuned_vc, y_tr)

    print(f"\n[{ts()}]  Fitting tuned ensemble...")
    tuned_pipe.fit(X_tr_arr, y_tr_arr)

    print(f"[{ts()}]  Predicting on test set...")
    y_pred    = tuned_pipe.predict(X_te.values)
    tuned_qwk = _qwk(y_te, y_pred)
    accuracy  = (y_pred == y_te.values).mean()

    # ── DISPLAY ALL RESULTS ──

    display_qwk_comparison(BASELINE_QWK, tuned_qwk)

    section("Tuned Ensemble — Classification Report")
    print(classification_report(
        y_te, y_pred,
        labels=classes,
        target_names=[f"Grade {c}" for c in classes],
        zero_division=0,
    ))

    display_confusion_matrix(y_te, y_pred, classes)

    display_results_table([
        ("Baseline (union soft_voting)",   "—",          f"{BASELINE_QWK:.4f}", "—"),
        ("RF  (individual best)",          f"{rf_score:.4f}",  "—",             "—"),
        ("SVM (individual best)",          f"{svm_score:.4f}", "—",             "—"),
        ("LR  (individual best)",          f"{lr_score:.4f}",  "—",             "—"),
        ("Tuned Ensemble (soft_voting)",   "—",          f"{tuned_qwk:.4f}", f"{accuracy:.4f}"),
    ])

    total_min = (time.time() - total_start) / 60
    sep("═")
    print(f"  ✓ Baseline QWK : {BASELINE_QWK:.4f}")
    print(f"  ✓ Tuned QWK    : {tuned_qwk:.4f}  ({'▲ +' if tuned_qwk > BASELINE_QWK else '▼ '}{abs(tuned_qwk - BASELINE_QWK):.4f})")
    print(f"  ✓ Accuracy     : {accuracy:.4f}")
    print(f"  ✓ Total time   : {total_min:.1f} min")
    sep("═")


if __name__ == "__main__":
    main()

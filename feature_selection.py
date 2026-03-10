"""
Feature Selection for Diabetic Retinopathy Detection
=====================================================
Dataset: Kaggle Diabetic Retinopathy Detection
This script extracts and selects the most informative features from retinal images.

Features extracted:
  - Color histogram features (RGB, HSV channels)
  - Texture features (GLCM: contrast, dissimilarity, homogeneity, energy, correlation)
  - Haralick texture features
  - HOG (Histogram of Oriented Gradients) features
  - Statistical features (mean, std, skewness, kurtosis per channel)
  - Lesion-based morphological features (exudates, microaneurysms proxies)

Feature selection methods:
  - Variance Threshold (remove near-zero variance)
  - Mutual Information
  - Random Forest importance
  - SelectKBest (ANOVA F-score)
  - Final ensemble of selected features saved to CSV
"""

import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from scipy.stats import skew, kurtosis

# Scikit-image
from skimage.feature import hog, graycomatrix, graycoprops
from skimage.color import rgb2hsv, rgb2gray
from skimage.filters import gabor

# Sklearn feature selection
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    mutual_info_classif,
    RFE,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG  — update paths if needed
# ─────────────────────────────────────────────
TRAIN_DIR   = r"C:\Users\navee\Downloads\train.zip.001\train"          # folder with .jpeg images
LABELS_CSV  = r"C:\Users\navee\Downloads\train.zip.001\trainLabels.csv"  # image,level

IMG_SIZE    = (256, 256)   # resize target
MAX_IMAGES  = None         # set an int (e.g. 500) to run on a subset for testing
K_BEST      = 100          # number of top features to keep via SelectKBest
RF_TOP_N    = 80           # number of top features from Random Forest importance
OUTPUT_DIR  = r"C:\Users\navee\Downloads\features"       # where output CSVs are saved

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. FEATURE EXTRACTION FUNCTIONS
# ─────────────────────────────────────────────

def color_histogram_features(img_rgb, bins=32):
    """Per-channel histogram for R, G, B and H, S, V."""
    features = []
    # RGB histograms
    for ch in range(3):
        hist, _ = np.histogram(img_rgb[:, :, ch], bins=bins, range=(0, 256))
        hist = hist / (hist.sum() + 1e-7)  # normalise
        features.extend(hist.tolist())
    # HSV histograms
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    for ch in range(3):
        hist, _ = np.histogram(img_hsv[:, :, ch], bins=bins, range=(0, 256))
        hist = hist / (hist.sum() + 1e-7)
        features.extend(hist.tolist())
    return features  # 6 * bins features


def statistical_features(img_rgb):
    """Mean, std, skewness, kurtosis for each RGB and HSV channel."""
    features = []
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    for ch in range(3):
        ch_data = img_rgb[:, :, ch].flatten().astype(np.float32)
        features += [ch_data.mean(), ch_data.std(),
                     float(skew(ch_data)), float(kurtosis(ch_data))]
    for ch in range(3):
        ch_data = img_hsv[:, :, ch].flatten()
        features += [ch_data.mean(), ch_data.std(),
                     float(skew(ch_data)), float(kurtosis(ch_data))]
    return features  # 24 features


def glcm_texture_features(gray_img):
    """
    GLCM texture: contrast, dissimilarity, homogeneity, energy, correlation
    at distances [1,3] and angles [0, π/4, π/2, 3π/4].
    """
    gray_uint8 = (gray_img * 255).astype(np.uint8)
    distances  = [1, 3]
    angles     = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    props      = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
    glcm       = graycomatrix(gray_uint8, distances=distances,
                              angles=angles, levels=256,
                              symmetric=True, normed=True)
    features = []
    for prop in props:
        result = graycoprops(glcm, prop)  # shape (len(distances), len(angles))
        features.extend(result.flatten().tolist())
    return features  # 5 * 2 * 4 = 40 features


def hog_features(gray_img):
    """HOG descriptor on a resized 128x128 patch."""
    resized = cv2.resize(gray_img, (128, 128))
    fd = hog(resized,
             orientations=8,
             pixels_per_cell=(16, 16),
             cells_per_block=(2, 2),
             feature_vector=True)
    return fd.tolist()  # 8 * (8*8) * 4 = 2048 — keep as-is; selection trims later


def gabor_features(gray_img):
    """Gabor filter responses at multiple frequencies and orientations."""
    features = []
    gray_f32 = gray_img.astype(np.float32)
    for freq in [0.1, 0.3, 0.5]:
        for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
            filt_real, filt_imag = gabor(gray_f32, frequency=freq, theta=theta)
            features += [filt_real.mean(), filt_real.std(),
                         filt_imag.mean(), filt_imag.std()]
    return features  # 3*4*4 = 48 features


def morphological_features(gray_img):
    """
    Proxy lesion features using morphological operations:
      - bright lesion count (exudates proxy)
      - dark lesion count (microaneurysm / haemorrhage proxy)
      - vessel density via top-hat transforms
    """
    gray_uint8 = (gray_img * 255).astype(np.uint8)

    # Top-hat for bright lesions (exudates)
    kernel_disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat      = cv2.morphologyEx(gray_uint8, cv2.MORPH_TOPHAT, kernel_disk)
    bright_mask = tophat > 30
    bright_area = bright_mask.sum()
    bright_mean = tophat[bright_mask].mean() if bright_area > 0 else 0

    # Black-hat for dark lesions
    blackhat    = cv2.morphologyEx(gray_uint8, cv2.MORPH_BLACKHAT, kernel_disk)
    dark_mask   = blackhat > 20
    dark_area   = dark_mask.sum()
    dark_mean   = blackhat[dark_mask].mean() if dark_area > 0 else 0

    # Blood vessel density (thin structures) via small top-hat
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    vessels      = cv2.morphologyEx(gray_uint8, cv2.MORPH_TOPHAT, kernel_small)
    vessel_density = (vessels > 10).mean()

    return [float(bright_area), float(bright_mean),
            float(dark_area),   float(dark_mean),
            float(vessel_density)]  # 5 features


def extract_all_features(img_path):
    """Load image and concatenate all feature groups."""
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None
    img_bgr  = cv2.resize(img_bgr, IMG_SIZE)
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray_img = rgb2gray(img_rgb)   # float64 in [0,1]

    feats = []
    feats.extend(color_histogram_features(img_rgb, bins=32))  # 192
    feats.extend(statistical_features(img_rgb))               #  24
    feats.extend(glcm_texture_features(gray_img))             #  40
    feats.extend(hog_features(gray_img))                      # variable
    feats.extend(gabor_features(gray_img))                    #  48
    feats.extend(morphological_features(gray_img))            #   5
    return feats


# ─────────────────────────────────────────────
# 2. BUILD FEATURE MATRIX
# ─────────────────────────────────────────────

def build_feature_matrix(labels_df, train_dir, max_images=None):
    records = []
    labels  = []

    df = labels_df.copy()
    if max_images:
        df = df.head(max_images)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        img_name = str(row["image"]) + ".jpeg"
        img_path = Path(train_dir) / img_name
        if not img_path.exists():
            img_path = Path(train_dir) / str(row["image"])   # fallback
        if not img_path.exists():
            continue

        feats = extract_all_features(img_path)
        if feats is None:
            continue
        records.append(feats)
        labels.append(int(row["level"]))

    n_feats = len(records[0]) if records else 0
    col_names = [f"feat_{i}" for i in range(n_feats)]
    X = pd.DataFrame(records, columns=col_names)
    y = pd.Series(labels, name="level")
    return X, y


# ─────────────────────────────────────────────
# 3. FEATURE SELECTION PIPELINE
# ─────────────────────────────────────────────

def run_feature_selection(X, y):
    print(f"\n[INFO] Raw feature matrix shape: {X.shape}")
    results = {}

    # --- Step 1: Variance Threshold ---
    vt = VarianceThreshold(threshold=0.001)
    X_vt = vt.fit_transform(X)
    vt_mask     = vt.get_support()
    vt_cols     = X.columns[vt_mask].tolist()
    results["variance_threshold"] = vt_cols
    print(f"[Step 1] After VarianceThreshold:  {X_vt.shape[1]} features")

    X_vt_df = pd.DataFrame(X_vt, columns=vt_cols)

    # --- Step 2: StandardScaler ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_vt_df)
    X_scaled_df = pd.DataFrame(X_scaled, columns=vt_cols)

    # --- Step 3: SelectKBest (ANOVA F-score) ---
    k = min(K_BEST, X_scaled_df.shape[1])
    skb = SelectKBest(score_func=f_classif, k=k)
    skb.fit(X_scaled_df, y)
    skb_cols = X_scaled_df.columns[skb.get_support()].tolist()
    results["selectkbest_anova"] = skb_cols
    print(f"[Step 2] After SelectKBest (ANOVA): {len(skb_cols)} features")

    # --- Step 4: Mutual Information ---
    mi_scores = mutual_info_classif(X_scaled_df, y, random_state=42)
    mi_series = pd.Series(mi_scores, index=X_scaled_df.columns).sort_values(ascending=False)
    mi_top    = mi_series.head(k).index.tolist()
    results["mutual_information"] = mi_top
    print(f"[Step 3] After MutualInfo (top {k}): {len(mi_top)} features")

    # --- Step 5: Random Forest Importance ---
    rf = RandomForestClassifier(n_estimators=100, random_state=42,
                                n_jobs=-1, class_weight="balanced")
    rf.fit(X_scaled_df, y)
    rf_imp    = pd.Series(rf.feature_importances_, index=X_scaled_df.columns)
    rf_top    = rf_imp.sort_values(ascending=False).head(RF_TOP_N).index.tolist()
    results["random_forest_importance"] = rf_top
    print(f"[Step 4] After RF importance (top {RF_TOP_N}): {len(rf_top)} features")

    # --- Step 6: Ensemble — union of all selected features ---
    ensemble_cols = list(set(skb_cols) | set(mi_top) | set(rf_top))
    results["ensemble_selected"] = ensemble_cols
    print(f"[Step 5] Ensemble union:  {len(ensemble_cols)} features")

    # --- Step 7: Intersection (conservative set) ---
    intersection_cols = list(set(skb_cols) & set(mi_top) & set(rf_top))
    results["ensemble_intersection"] = intersection_cols
    print(f"[Step 6] Ensemble intersection: {len(intersection_cols)} features")

    return results, rf_imp, mi_series, X_scaled_df


# ─────────────────────────────────────────────
# 4. SAVE OUTPUTS
# ─────────────────────────────────────────────

def save_outputs(X_raw, y, results, rf_imp, mi_series, X_scaled_df, output_dir):
    out = Path(output_dir)

    # Full raw features + label
    raw_path = out / "raw_features.csv"
    X_raw_copy = X_raw.copy()
    X_raw_copy["level"] = y.values
    X_raw_copy.to_csv(raw_path, index=False)
    print(f"\n[SAVED] Raw features → {raw_path}")

    # Ensemble-selected features
    ens_cols  = results["ensemble_selected"]
    ens_path  = out / "ensemble_selected_features.csv"
    ens_df    = X_scaled_df[ens_cols].copy()
    ens_df["level"] = y.values
    ens_df.to_csv(ens_path, index=False)
    print(f"[SAVED] Ensemble selected ({len(ens_cols)} feats) → {ens_path}")

    # Intersection-selected features (most robust)
    int_cols  = results["ensemble_intersection"]
    int_path  = out / "intersection_selected_features.csv"
    int_df    = X_scaled_df[int_cols].copy()
    int_df["level"] = y.values
    int_df.to_csv(int_path, index=False)
    print(f"[SAVED] Intersection selected ({len(int_cols)} feats) → {int_path}")

    # Feature importance scores
    scores_df = pd.DataFrame({
        "feature":            rf_imp.index,
        "rf_importance":      rf_imp.values,
        "mutual_information": [mi_series.get(f, 0) for f in rf_imp.index],
    }).sort_values("rf_importance", ascending=False)
    scores_path = out / "feature_importance_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"[SAVED] Feature scores → {scores_path}")

    # Selected feature name lists
    for method, cols in results.items():
        p = out / f"selected_{method}.txt"
        with open(p, "w") as f:
            f.write("\n".join(cols))
        print(f"[SAVED] {method} list → {p}")


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Diabetic Retinopathy — Feature Extraction & Selection")
    print("=" * 60)

    # Load labels
    labels_df = pd.read_csv(LABELS_CSV)
    print(f"\n[INFO] Loaded {len(labels_df)} label records.")
    print(f"[INFO] Class distribution:\n{labels_df['level'].value_counts().sort_index()}")

    # Build feature matrix
    X, y = build_feature_matrix(labels_df, TRAIN_DIR, max_images=MAX_IMAGES)
    print(f"\n[INFO] Feature extraction complete. Shape: {X.shape}")

    # Run feature selection
    results, rf_imp, mi_series, X_scaled_df = run_feature_selection(X, y)

    # Save all outputs
    save_outputs(X, y, results, rf_imp, mi_series, X_scaled_df, OUTPUT_DIR)

    print("\n[DONE] Feature selection complete!")
    print(f"       Outputs saved to: {OUTPUT_DIR}")
    print("\nRecommended file for ensemble model input:")
    print("  → ensemble_selected_features.csv  (union — broader, higher recall)")
    print("  → intersection_selected_features.csv  (intersection — tighter, higher precision)")


if __name__ == "__main__":
    main()

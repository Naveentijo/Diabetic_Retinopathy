# Diabetic Retinopathy Detection
### Feature Selection + Random Forest (Bagging) | Big Data Analytics Project

> **Student:** Naveen Tijo | naveen.tijo@btech.christuniversity.in  
> **Dataset:** Kaggle Diabetic Retinopathy Detection (16,802 retinal images)  
> **Primary Metric:** Quadratic Weighted Kappa (QWK)

---

## What This Project Does

Builds an end-to-end machine learning pipeline to automatically grade **Diabetic Retinopathy (DR)** severity from retinal fundus images. DR is graded on a 5-point scale:

| Grade | Severity |
|-------|----------|
| 0 | No DR (Healthy) |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR (most dangerous) |

---

## Project Structure

```
train.zip.001/
├── train/                          ← retinal image files (.jpeg)
├── trainLabels.csv                 ← image filename + grade label
└── features/
    ├── raw_features.csv                    ← all ~1877 extracted features
    ├── ensemble_selected_features.csv      ← union 220 features (primary)
    ├── intersection_selected_features.csv  ← intersection 7 features
    ├── feature_importance_scores.csv
    ├── model_comparison_results/           ← confusion matrices, reports, charts
    ├── feature_selection_impact/           ← impact analysis charts and CSV
    └── tuning_results/                     ← hyperparameter tuning output

Implementation/
├── feature_selection.py            ← Step 1: extract + select features
├── model_comparison.py             ← Step 2: train and compare all models
├── feature_selection_impact.py     ← Step 3: measure feature selection effect
└── hyperparameter_tuning.py        ← Step 4 (optional): tune model params
```

---

## Prerequisites

**Python version:** 3.14

**Install all dependencies:**
```powershell
pip install opencv-python scikit-image scikit-learn imbalanced-learn pandas numpy matplotlib seaborn scipy
```

> **Important:** If pip gives an error on Python 3.14, add the `--break-system-packages` flag:
> ```powershell
> C:/Python314/python.exe -m pip install opencv-python scikit-image scikit-learn imbalanced-learn pandas numpy matplotlib seaborn scipy
> ```

---

## Steps for Execution

Run the scripts **in order**. Each script depends on the output of the previous one.

---

### Step 1 — Feature Extraction & Selection
**Script:** `feature_selection.py`  
**Runtime:** ~30–60 minutes (full 16,802 images)

```powershell
C:/Python314/python.exe "d:/4th SEM/Big data Analytics/Implementation/feature_selection.py"
```

**What it does:**
- Loads each retinal image, resizes to 256×256
- Extracts 6 types of hand-crafted features per image (~1877 total)
- Applies 4 feature selection algorithms
- Saves 3 feature CSVs to the `features/` folder

**Outputs saved:**
```
features/raw_features.csv                   ← ~1877 features, all samples
features/ensemble_selected_features.csv     ← 220 features (union selection)
features/intersection_selected_features.csv ← 7 features (all 4 methods agreed)
features/feature_importance_scores.csv
features/selected_variance.txt
features/selected_anova.txt
features/selected_mi.txt
features/selected_rf.txt
```

---

### Step 2 — Model Comparison
**Script:** `model_comparison.py`  
**Runtime:** ~60–90 minutes

```powershell
C:/Python314/python.exe "d:/4th SEM/Big data Analytics/Implementation/model_comparison.py"
```

**What it does:**
- Loads `ensemble_selected_features.csv` (220 features)
- Trains 5 models with 3-fold CV and SMOTE: Random Forest (Bagging), Decision Tree, KNN, Linear SVM, Logistic Regression
- Evaluates on 20% held-out test set
- Saves all results to `model_comparison_results/`

**Outputs saved:**
```
features/model_comparison_results/
├── classification_report_Random_Forest_Bagging.txt
├── classification_report_Decision_Tree.txt
├── classification_report_K-Nearest_Neighbours.txt
├── classification_report_Linear_SVM.txt
├── classification_report_Logistic_Regression.txt
├── confusion_matrix_Random_Forest_Bagging.png
├── confusion_matrix_Decision_Tree.png
├── confusion_matrix_K-Nearest_Neighbours.png
├── confusion_matrix_Linear_SVM.png
├── confusion_matrix_Logistic_Regression.png
├── qwk_comparison.png
└── results_summary.csv
```

---

### Step 3 — Feature Selection Impact Analysis
**Script:** `feature_selection_impact.py`  
**Runtime:** ~10 minutes

```powershell
C:/Python314/python.exe "d:/4th SEM/Big data Analytics/Implementation/feature_selection_impact.py"
```

**What it does:**
- Runs Random Forest on 3 feature sets under identical conditions:
  - Raw features (1877) — no selection applied
  - Union features (220) — 4-method ensemble selection
  - Intersection features (7) — all 4 methods agreed
- Quantifies exactly what feature selection contributed

**Outputs saved:**
```
features/feature_selection_impact/
├── confusion_matrix_Raw_(no_selection).png
├── confusion_matrix_Union_(220_features).png
├── confusion_matrix_Intersection_(7_features).png
├── feature_selection_impact.png      ← QWK bar chart + scatter plot
├── per_class_recall_comparison.png   ← recall per grade across all 3 sets
└── feature_selection_impact_summary.csv
```

---

### Step 4 — Hyperparameter Tuning (Optional)
**Script:** `hyperparameter_tuning.py`  
**Runtime:** ~2–3 hours

```powershell
C:/Python314/python.exe "d:/4th SEM/Big data Analytics/Implementation/hyperparameter_tuning.py"
```

**What it does:**
- Manual random search: RF (8 configs), SVM (6 configs), LR (6 configs)
- Uses 3-fold CV on training set
- Results printed to terminal (not saved to file)

**Best parameters found:**
| Model | Best Config |
|-------|------------|
| Random Forest | n_estimators=100, max_depth=10, min_samples_split=4, max_features=log2 |
| Linear SVM | C=2.0 |
| Logistic Regression | C=5.0 |

---

## Results Summary

### Model Comparison (Union — 220 features)

| Model | Type | Test QWK | Accuracy | Macro F1 |
|-------|------|----------|----------|----------|
| **Random Forest** | **Bagging ★** | **0.1772** | **53.8%** | **0.268** |
| Logistic Regression | Linear | 0.1097 | 31.4% | 0.213 |
| Linear SVM | Margin-based | 0.1075 | 30.5% | 0.208 |
| Decision Tree | Tree | 0.0549 | 38.7% | 0.215 |
| KNN | Instance-based | 0.0544 | 14.4% | 0.140 |

### Feature Selection Impact (Random Forest only)

| Feature Set | Features | Test QWK | CV Stability | Train Time |
|-------------|----------|----------|--------------|------------|
| Raw (no selection) | 1877 | 0.1824 | Poor (gap=0.033) | ~4 min |
| **Union (selected)** | **220** | **0.1772** | **Good (gap=0.004)** | **~2.6 min** |
| Intersection (all agree) | 7 | 0.0482 | — | ~0.8 min |

> **Union feature selection** reduced dimensionality by 88%, improved model generalisation stability, improved Grade 4 recall (35% → 40%), and reduced training time by 35% — with only a 0.005 drop in test QWK.

---

## Known Issues & Important Notes

**Python 3.14 compatibility:**
- `cross_validate()` and `cross_val_score()` are **not used** in any script — they cause joblib deadlocks on Python 3.14
- All cross-validation is implemented as a manual `for` loop over `StratifiedKFold` splits
- All models use `n_jobs=1` — do **not** change this to `-1`

**SMOTE placement:**
- SMOTE is applied **inside** each CV fold using `ImbPipeline`, not on the full dataset
- This prevents synthetic samples from leaking into validation folds

**SVM implementation:**
- `SVC(kernel='rbf')` was replaced with `LinearSVC + CalibratedClassifierCV` for ~100x faster training on 13,000 samples

**Memory:**
- Raw feature extraction loads all images into memory. If you run out of RAM, reduce batch size in `feature_selection.py` or use a machine with 8GB+ RAM.

---

## Feature Extraction Details

| Feature Type | Captures | Count |
|-------------|----------|-------|
| Color Histograms | RGB + HSV distributions (32 bins) | 192 |
| Statistical | Mean, Std, Skewness, Kurtosis per channel | 24 |
| GLCM Texture | Contrast, homogeneity, energy, correlation | 40 |
| HOG | Edge and shape patterns | ~1600 |
| Gabor Filters | Multi-scale, multi-orientation texture | 48 |
| Morphological | Bright/dark lesion proxies, vessel density | 5 |
| **Total raw** | | **~1877** |

## Feature Selection Details

| Algorithm | Category | Output |
|-----------|----------|--------|
| Variance Threshold | Unsupervised filter | Removes ~480 near-zero variance features |
| SelectKBest (ANOVA F-score) | Supervised filter (linear) | Top 100 |
| Mutual Information | Supervised filter (non-linear) | Top 100 |
| RF Feature Importance | Embedded method | Top 80 |
| **Union of all** | | **220 features** |
| **Intersection of all** | | **7 features** |

---

## References

1. Kaggle Diabetic Retinopathy Detection — https://www.kaggle.com/competitions/diabetic-retinopathy-detection
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Chawla et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321–357.
4. Dalal & Triggs (2005). Histograms of Oriented Gradients for Human Detection. *CVPR*.
5. Haralick, R. M. (1979). Statistical and Structural Approaches to Texture. *Proc. of IEEE*, 67(5).
6. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

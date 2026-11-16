# Rotating Beam DeepLabCut Analysis

A short overview of the Python scripts used for the rotating beam behavioral test analysis based on DeepLabCut tracking data.

---

## Workflow 
```text
DeepLabCut CSV files
        ↓
Feature extraction
        ↓
Stroke-effect analysis
        ↓
Late-timepoint / group comparison
        ↓
Visualization, PCA, outlier checks, and feature selection
```

---

## Script Overview

| Script | What it does |
|---|---|
| `rotating_beam_FeatureExtraction.py` | Extracts behavioral features from DeepLabCut tracking files. It processes body-part coordinates, filters low-confidence points, smooths trajectories, detects the valid trial window, and calculates movement, posture, paw-contact, slip, drop, and speed-related features. |
| `stroke_effect_analysis.py` | Analyzes the early stroke effect, mainly by comparing baseline/day 0 with day 2. It aggregates repeated trials per mouse, detects outliers, performs paired statistical tests, and applies FDR correction. |
| `stroke_effected_features_day2_vs_day12.py` | Follows up on stroke-affected features and checks whether they remain changed at a later time point, usually day 12. |
| `rotating_beam_day12_feature_stats.py` | Compares the two experimental groups at a selected late time point, mainly day 12. It selects a suitable statistical test, calculates effect sizes, and applies FDR correction. |
| `l1_logistic_feature_selection.py` | Uses L1-regularized logistic regression to identify features that best separate the experimental groups. It ranks informative features and checks model performance with cross-validation. |
| `run_fixed10_l1.py` | Runs L1 logistic regression using a fixed list of ten selected features. This is useful for testing the performance of a predefined feature set. |
| `PCA_selected_features.py` | Performs PCA on selected features to visualize whether groups separate in a lower-dimensional feature space. |
| `pca_targeted_imputation_outlier.py` | Runs PCA after replacing one specific problematic feature value with a group-based median value. This helps check how a suspected outlier or missing value affects the PCA result. |
| `check_mouse_feature_outlier.py` | Checks whether a selected mouse has unusual feature values compared with reference mice. It reports standard z-scores, robust z-scores, and IQR-based outlier flags. |
| `visualize_top10_features.py` | Creates visual summaries for the top ten selected features, including boxplots, violin plots, and group-level comparisons. |

---

## Suggested Reading Order

1. `rotating_beam_FeatureExtraction.py`  
2. `stroke_effect_analysis.py`  
3. `stroke_effected_features_day2_vs_day12.py`  
4. `rotating_beam_day12_feature_stats.py`  
5. `visualize_top10_features.py`  
6. `PCA_selected_features.py` / `pca_targeted_imputation_outlier.py`  
7. `l1_logistic_feature_selection.py` / `run_fixed10_l1.py`  
8. `check_mouse_feature_outlier.py`

---

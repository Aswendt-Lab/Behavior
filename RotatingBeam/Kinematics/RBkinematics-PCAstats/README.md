# RBkinematics-PCAstats

[Pipeline comparison](../README.md) · [AI handover](../AI_HANDOVER.md) · [Source review](SOURCE_REVIEW.md) · [Validation](VALIDATION.md)

This component preserves the rotating-beam analysis scripts from [Aswendt-Lab/Behavioural_analysis](https://github.com/Aswendt-Lab/Behavioural_analysis/tree/9bc7ae76faffccf11448aef140a43ca6b5761f27/RotatingBeam/Deeplabcut_Analysis), commit `9bc7ae76faffccf11448aef140a43ca6b5761f27`. The executable source is **unchanged**. Source checksums are in [SOURCES.json](SOURCES.json); original explanations are retained in [UPSTREAM_README.md](UPSTREAM_README.md). This guide describes the local layout, entry points and remaining reuse constraints.

The workflow extracts features from DLC CSVs, aggregates trials at mouse level, investigates early/late changes and treatment-group differences, then uses PCA, feature selection and plots for exploration. It is not a pose network, a fitted PCA model, or a validated pretrained behavioral classifier. The fixed-ten-feature L1 script is an analysis recipe, not a general model trained on independent data.

## Installation and source integrity

From the `Behavior` repository root:

```bash
conda env create -f RotatingBeam/Kinematics/RBkinematics-PCAstats/environment.yml
conda activate rb-pca-stats
```

Alternatively install [requirements.txt](requirements.txt) in a suitable Python 3.10+ analysis environment. The environment/requirements are local proposed recipes, not recovered upstream lockfiles; a fresh environment solve and full cohort run have not been validated. Core analysis uses NumPy, pandas, SciPy, scikit-learn, statsmodels and matplotlib. It does not need DLC, PyTorch or a GPU. Optional GRU and HDF5 requirements belong to the separate component.

Check the copied source with standard-library Python:

```bash
python RotatingBeam/Kinematics/RBkinematics-PCAstats/verify_source.py
```

After deliberate changes, retain the upstream hashes as the baseline and document modified files; do not rewrite provenance to imply modified code is untouched upstream source.

## Original extraction contract

The extractor looks only for CSVs in these folders:

```text
input-root/
├── sham_stroke/
│   └── 12_617_4_60.0_cropDLC_...csv
└── tDCS_stroke/
    └── 12_618_4_60.0_cropDLC_...csv
```

The filename supplies **day, mouse ID, trial and FPS** in that order. This is an illustrative naming contract, not example study data. Files must contain the 19 named mouse/beam landmarks with three DLC CSV header rows. The loader accepts our published GPU CSV contents, but their original filenames and folder layout do not satisfy this contract. The published examples have no supplied experimental metadata sufficient for cohort analysis; do not rename them with invented animal/day/group assignments. A future manifest adapter is an explicit pending task.

With real inputs already satisfying the contract:

```bash
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/rotating_beam_FeatureExtraction.py --input-root /path/to/study-input --output-root local-projects/pca-study/extraction --beam-length-cm 120 --save-processed
```

The main outputs are `rotating_beam_features.csv`, `rotating_beam_qc.csv`, `rotating_beam_feature_definitions.csv`, `analysis_config.json`, and optional per-trial preprocessed CSVs. Unlike the other component, this script can reuse/overwrite output paths; choose a fresh destination. The configuration JSON records only a subset of its hard-coded settings and does not provide a complete provenance record.

## Methods and parameters

The extractor flips image y using a 1080-pixel constant, takes median beam endpoints, subtracts the top beam line from y, shifts x to the beam start, and converts to cm using the requested span (default **120 cm**). This is slope subtraction rather than the orthonormal beam-frame projection used in GRUclassifier. Low-likelihood x/y values are masked at **0.9** after calibration, then interpolated/smoothed before trial selection.

Selection starts near the beam surface and ends for turn, drop, finish, stopping, timeout or disappearance. Defaults include **115-cm finish**, **60-s maximum duration**, and **10-s stop/disappearance windows**. Several interpolation, stance-search and smoothing windows use frame counts; their physical duration depends on recording FPS. Other settings are constants inside the source, not supported CLI options.

Features overlap the thesis-derived measurements: crossing time/distance/speed; paw velocity and contact; posture; six limb-joint inner angles and angular velocities; and gait-cycle and hindlimb-drop measures. Additional features, marked with `*` in many output names, include head–neck angles, foot slips, pause counts/durations, step frequency, duty factors, symmetry/coordination measures, posture proxies and a composite performance index. Preserve literal output names, units and definitions when loading them into later scripts.

Important differences are retained: short-gap interpolation currently uses a per-side limit; longer missing intervals can enter cycle detection via forward filling; no detected start returns frame zero; drop counting excludes the first ten frames; and the composite averages differently scaled quantities. These are documented behavior, not validated choices for every recording. See [SOURCE_REVIEW.md](SOURCE_REVIEW.md).

## Downstream scripts and inputs

Run any script with `--help` to inspect its exact flags. Some use underscore flags and some use hyphens; some prompt interactively when paths are omitted.

| Script in `scripts/` | Inputs / purpose | Important constraint |
| --- | --- | --- |
| `stroke_effect_analysis.py` | Trial-level extraction table; aggregates mean/median per mouse and performs paired early-day tests, consensus outlier handling and FDR | Defaults pool the named sham/tDCS stroke groups and compare days 0 and 2; choose the scientific comparison explicitly |
| `stroke_effected_features_day2_vs_day12.py` | Raw features, prior significant-results table and prior outlier table; writes filtered trials, mouse-level mean/median and later-day statistics | Cohort-specific early/late logic, exclusions and day-12/13 pooling remain in the source |
| `rotating_beam_day12_feature_stats.py` | Mouse-level table with group, mouse ID and day; effect sizes and between-group tests with FDR | Default groups `sham`/`tDCS`, pooled days 12/13 |
| `PCA_selected_features.py` | Mouse-level table; selected-feature PCA, loadings, scores and figures | Selected features and day pooling are study-specific; PCA separation is descriptive |
| `l1_logistic_feature_selection.py` | Mouse-level table plus late-day statistics CSV; statistical prefilter, L1 CV ranking and correlation pruning | Outcome prefilter must be independent or nested inside training partitions for predictive validation |
| `run_fixed10_l1.py` | Mouse-level table containing its fixed ten features; L1 evaluation | Fixed feature set and per-row split design require review for repeated observations |
| `visualize_top10_features.py` | Feature table and script-selected settings; group/feature figures | Verify selected columns, grouping and units |
| `check_mouse_feature_outlier.py` | Mouse-level table and target/reference settings; z-score/robust/IQR diagnostics | Diagnostics do not automatically justify deleting an animal |
| `pca_targeted_imputation_outlier.py` | Mouse-level table, specified mouse/group/feature; replaces that value with other group members' median before PCA | Explicit sensitivity analysis; do not use as undisclosed routine preprocessing |

Example paired analysis with all output paths supplied:

```bash
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/stroke_effect_analysis.py --input_csv local-projects/pca-study/extraction/rotating_beam_features.csv --results_csv local-projects/pca-study/early-results.csv --outliers_csv local-projects/pca-study/early-outliers.csv --groups sham_stroke tDCS_stroke --days 0 2
```

Once a suitable mouse-level table exists:

```bash
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/rotating_beam_day12_feature_stats.py --input-csv /path/to/mouse_level_median.csv --output-csv local-projects/pca-study/late-statistics.csv --days 12 13 --group1 sham --group2 tDCS
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/PCA_selected_features.py --input-csv /path/to/mouse_level_median.csv --output-dir local-projects/pca-study/pca --days 12 13 --groups sham tDCS
```

These are command templates with explicit historical settings, not results or a generic recommended study design. Do not feed GRUclassifier's `features.csv` directly into these scripts: metadata names, feature definitions, numerical processing and expected aggregation differ. Build and test an explicit schema adapter before combining outputs.

## Scientific and software validation

Source checksums, Python syntax, imports/CLI help, eight CSV-loading checks and the interpolation probe are documented in [VALIDATION.md](VALIDATION.md). Full extraction, event accuracy, cohort statistics, PCA conclusions and classifier performance have not been established by this import. Validate geometry, missing-data behavior, traversal intervals and gait against reviewed videos before scientific use. Keep all exclusions, aggregation, day pooling and imputation visible in the analysis record.

The companion [AI handover](../AI_HANDOVER.md) lists the concrete next steps. License and authorship are retained in [NOTICE.md](NOTICE.md) and the upstream [GPL v3 license](LICENSE).

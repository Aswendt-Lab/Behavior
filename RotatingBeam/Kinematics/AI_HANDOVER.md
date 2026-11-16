# Handover for AI-assisted use and development

Updated **16 November 2026**. Read [README.md](README.md), then the selected component's README, usage, source notice, numerical definitions and validation record. The current request is to keep **both pipelines available and clearly documented**. It does not establish that the two algorithms are interchangeable or that either study's reported biological performance transfers to new recordings.

## Current layout and provenance

```text
RotatingBeam/Kinematics/
├── README.md
├── AI_HANDOVER.md
├── RBkinematics-GRUclassifier/
│   ├── README.md, USAGE.md, CHANGES_FROM_THESIS.md, SOURCE_REVIEW.md, VALIDATION.md
│   ├── LICENSE, NOTICE.md, environment.yml, requirements.txt
│   ├── run.py
│   ├── rbkinematics/                 # Python package name remains unchanged
│   ├── examples/                    # synthetic generator and manifest/config templates
│   └── tests/
└── RBkinematics-PCAstats/
    ├── README.md, UPSTREAM_README.md, SOURCE_REVIEW.md, VALIDATION.md
    ├── LICENSE, NOTICE.md, SOURCES.json
    ├── environment.yml, requirements.txt, verify_source.py
    ├── CLI_CHECKS.json, SMOKE_CHECKS.json
    └── scripts/                     # ten unchanged upstream Python scripts
```

GRUclassifier adapts the [2021 GIN archive](https://doi.gin.g-node.org/10.12751/g-node.0ql8po/), revision `6b798e46bf1d22c198e0407dfabc7974c25d1e5f`, with **CC BY-NC-SA 4.0** provenance. It is version 2.0.0, deliberately changing geometry, some events/features and evaluation from the original notebooks. It retains the 221 feature names, not numerical identity to the thesis outputs.

PCAstats copies the rotating-beam scripts from [Behavioural_analysis](https://github.com/Aswendt-Lab/Behavioural_analysis), revision `9bc7ae76faffccf11448aef140a43ca6b5761f27`, with the upstream **GPL v3** license. Files listed in `SOURCES.json` are byte-identical to upstream. Local guides/recipes/check reports are additions. The broader older multi-assay scripts, MRI/study data and historical figures were not imported. Keep author comments and source attribution. Do not apply the root Apache license to either imported component or silently combine their license histories.

The former `RotatingBeam/Kinematics/run.py`, package, environment, examples and tests moved under **RBkinematics-GRUclassifier**. No compatibility wrapper remains at the old path. Update external scripts, IDE launch configurations, `PYTHONPATH` and saved commands. Archived logs or scripts under ignored `local-projects` may still refer to the old path; they are historical artifacts, not current entry points.

## Three different kinds of model

1. **DLC pose model:** `RotatingBeam/DLC-Network/RotatingBeam3.1-GPU`, recovered shuffle **9 / 150000**, packaged as native `snapshot-000`. Produces coordinates and likelihoods. MPS numerical parity is tested; CUDA/Windows remain target-validation work. The separate original Intel model is shuffle 7 / 175000.
2. **GRUclassifier downstream models:** feature classifiers or a trajectory GRU, fitted for a particular labeled behavioral task. The component includes training/prediction code and synthetic checks, not a fitted study classifier. Synthetic test models are not scientific deliverables.
3. **PCAstats analyses:** selected-feature PCA, group statistics and L1 selection. PCA separation is descriptive; selecting features or imputing a chosen animal from its known group's distribution does not establish predictive performance.

Do not resume DLC training or treat the kinematics folder names as additional DLC networks when working on these analyses.

## Environments and entry points

All examples below assume the **Behavior repository root**. Use a fresh output directory for each run and keep generated artifacts outside the source folders, normally under ignored `local-projects/`.

GRUclassifier proposed environment:

```bash
conda env create -f RotatingBeam/Kinematics/RBkinematics-GRUclassifier/environment.yml
conda activate rb-kinematics
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py --help
python -m unittest discover -s RotatingBeam/Kinematics/RBkinematics-GRUclassifier/tests -v
```

PyTorch is optional for feature extraction/classification and required for the GRU. Choose a platform-appropriate PyTorch build; Captum is optional for attributions. Existing tests used the installed ARM analysis environment, not a freshly solved environment. Extraction is CPU analysis; selecting MPS/CUDA applies to the optional GRU, not automatically to every calculation.

PCAstats proposed environment and smoke entry points:

```bash
conda env create -f RotatingBeam/Kinematics/RBkinematics-PCAstats/environment.yml
conda activate rb-pca-stats
python RotatingBeam/Kinematics/RBkinematics-PCAstats/verify_source.py
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/rotating_beam_FeatureExtraction.py --help
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/PCA_selected_features.py --help
```

This component needs no GPU, DLC or PyTorch. Some script options contain underscores and others hyphens; inspect actual `--help`. Do not omit output arguments on scripts that otherwise prompt interactively. The proposed recipes are not upstream lockfiles or tested clean-install guarantees. Do not install the broad unpinned upstream Docker stack merely to run these ten scripts.

## Input and output contracts

**GRUclassifier:** the manifest template and `USAGE.md` define `video_id`, `dlc_file`, actual positive `fps`, stable `animal_id`, optional `group`/`timepoint` and explicit training `split`. A manifest's relative input paths resolve relative to that manifest. Classifier training requires animal-separated train/validation/test partitions, with each class represented. The package checks repeated animals and pose fingerprints across partitions. Do not derive animal identity from a scorer or create arbitrary partitions of overlapping windows.

Configure physical beam length, finish distance, direction, separate beam/body confidence thresholds and timing/event settings using JSON. `extract` writes `features.csv`, `quality.csv`, `provenance.json`, feature schema, per-video preprocessed coordinates, angles, steps and events. Review failed recordings and missingness before learning. Saved model pipelines depend on this numerical feature version and configuration. Feature-classifier outputs are per recording; animals with more trials contribute more observations, so additional study-level aggregation may be needed.

**PCAstats:** the unchanged extractor accepts CSVs only from `sham_stroke`/`tDCS_stroke` subfolders and parses `day_mouse_trial_fps_crop...` filenames. Settings beyond beam length mostly remain constants. Outputs include `rotating_beam_features.csv`, QC, partial config and definitions; later scripts expect particular group/mouse/day schemas, aggregation and selected columns. A GRUclassifier output CSV is **not** a drop-in equivalent. Some scripts overwrite output files. Preserve an upstream result when reproducing it, and create a separate output for revised methods.

The [eight supplied examples](../DLC-Network/examples/README.md) contain raw videos, historical and current pose exports and verification references. They are suitable for loaders, calibration/event review and defined comparisons. Their experimental group/day/outcome metadata were not supplied. Do not invent those fields or train/report a scientific classifier on fabricated labels. The PCAstats loader reads all eight files, but its metadata parser rejects their original recording names. Use the synthetic GRU demo for software execution checks only.

## Known scientific differences and unresolved work

- **Geometry:** GRUclassifier uses confidence-filtered beam endpoints and an orthonormal frame. PCAstats calibrates before likelihood masking and uses slope subtraction. Planar correction does not address perspective. Compare calibration first, before attributing feature differences to gait.
- **Missing paw data:** GRUclassifier leaves long gaps unknown; PCAstats fills ten-frame gaps with its default bidirectional five-frame limit and can forward-fill longer gaps for cycles. Lower-confidence shuffle-9 paws make this material. Do not hide the problem by lowering the likelihood threshold.
- **Events:** start/end, drop duration/exclusion and time/distance definitions differ. GRUclassifier reports no-start failures; PCAstats may use frame zero. Compare event frame indices on the raw videos, not only final feature vectors.
- **Angles:** both current implementations use unsigned inner angles in 0–180 degrees. Do not describe the newly imported source as using the original notebook's 360-degree flip convention. Smoothing, geometry and phase selection still affect angle summaries.
- **Extra features:** PCAstats includes slips, pauses, symmetry/coordination and a performance index. Its unscaled composite is exploratory. Preserve component units and definition/version metadata before adding it elsewhere.
- **Statistics:** document treatment/group/day pooling, pairing, repeated trials, exclusions, FDR family and sensitivity analyses. Targeted group-median replacement is an explicit sensitivity analysis, not undisclosed cleaning.
- **Prediction:** outcome-statistics prefiltering before outer CV risks leakage if computed on the same tested animals. The L1 pipeline fits imputation/scaling on the outer training set before its internal `LogisticRegressionCV`; a fully nested preprocessing design differs. Review the fixed-feature script's per-row splitting when an animal has multiple days. Keep an independent final test set and animal-level boundaries.
- **Pose confidence:** the current shuffle-9 examples include sparse SP right-beam observations and lower coverage for some paws. Numerical fidelity to TensorFlow is not proof that confident coordinates are anatomically correct or that downstream features/classifiers transfer unchanged.

## Validation status at handover

- **GRUclassifier relocation:** all **9 automated tests passed** at the new path, including synthetic geometry/gait, failure/provenance handling, all eight feature classifiers and a complete CPU GRU train/save/reload/predict check. Historical real-recording CSV/HDF5 consistency is documented in its `VALIDATION.md`. A small MPS GRU pass was previously tested; full study GRU training, biological accuracy, CUDA and fresh environment reproduction remain unvalidated.
- **PCAstats import:** all **12 source files** (ten Python scripts, upstream README and license) match upstream hashes. All ten scripts pass import/`--help`. Loader checks cover **3453 frames**; filename incompatibility and the interpolation behavior are reproduced in `SMOKE_CHECKS.json`. Full extraction/statistics/PCA/classifier results have not been validated by this import.
- These checks do not establish numerical equivalence between the pipelines, reproduction of published study scores, or superiority of one biological method. `DLC-Network/examples` verification concerns pose exports, not kinematics ground truth.

## Recommended next development sequence

1. Preserve the current two-component state and provenance. Before changing code, inspect working-tree changes and Git history. When publishing, stage only the requested component/documentation changes and keep ignored `local-projects` outside the commit unless explicitly requested.
2. Agree the scientific task and obtain real recording metadata. Implement a separate, tested PCAstats manifest/schema adapter without renaming records or changing group assignments silently. Keep original source distinguishable from adapted code.
3. Build a feature dictionary mapping source names, units, formulas, denominators, gap policies and selection intervals. Flag non-equivalent definitions; do not silently pool tables or reuse fitted models across versions.
4. Compare both on identical pose inputs, measured FPS, calibration and controlled intervals. Review starts/stops/falls and gait phases manually across successful, turning, low-confidence and fall recordings. Then assess differences on automatically selected intervals.
5. Correct or expose PCAstats interpolation, smoothing, cycle windows and no-start behavior with targeted regression cases. Record before/after results and source changes, rather than overwriting the baseline evidence.
6. Add or adapt additional features only with explicit units/QC. Validate study-level statistics and animal-separated predictive evaluation using appropriate labeled data. Preserve exploratory versus confirmatory analyses.
7. Verify a clean environment and chosen target platforms when needed. Recheck documentation links, source manifests and test commands after any reorganization. Obtain no scientific performance claims from synthetic demos or CLI success.

Do not merge methods, lower cutoffs, remove difficult recordings, rewrite source checksums, alter metadata, or present inferred labels as supplied facts simply to make a pipeline run. Explain deliberate numerical changes and their practical effect in the component's definitions and validation record.

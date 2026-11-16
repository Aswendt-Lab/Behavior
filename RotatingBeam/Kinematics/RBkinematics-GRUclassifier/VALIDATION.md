# Validation of the reusable implementation

These checks establish execution and defined numerical behavior, not reproduction of the thesis's biological conclusions or classifier accuracy.

## Automated checks

Run from the repository root:

```bash
python -m unittest discover -s RotatingBeam/Kinematics/RBkinematics-GRUclassifier/tests -v
```

The suite covers:

- Known 90/180-degree joint angles, mirroring, and degenerate vectors.
- Beam calibration invariant to planar rotation/translation, opposite traversal direction, and rejection of low-confidence beam points.
- Synthetic periodic gait with known cycle duration and stride displacement; no cycles bridging a long unknown interval.
- Failed starts, invalid/unknown configuration, and timeout/stop/disappearance timing in seconds.
- CSV versus HDF5 equivalence despite reordered columns, 221-column schema, per-recording failures, checksums, and non-overwrite behavior.
- Animal-partition leakage rejection, all eight feature classifiers, persistence, and applying a saved model.
- Complete CPU GRU training, validation, checkpoint reload, prediction on new extraction outputs, per-window/per-video evaluation, and processing every batch including the final partial batch. If Captum is installed, the same test verifies 60 finite signed class/landmark/coordinate attribution rows.

The complete suite passed with and without optional Captum. CPU tests use synthetic recordings; resulting classifier scores are not scientific performance measurements.

## User-supplied real recording

The reference recording `PB_T2_8_1_BL_rotatingbeam_1` contains 312 frames at 1650×274 pixels. Its measured raw-video FPS is 28.314729104274434. Running extraction independently on the supplied original TensorFlow prediction CSV and HDF5 produced:

| Measurement | Result |
| --- | --- |
| Selected original frames | 100–246 inclusive (147 frames) |
| Termination | `finish` |
| Elapsed selected interval | 5.156327 s |
| Accepted snout displacement | 111.800699 cm |
| Interval-average speed | 21.682236 cm/s |

Both input formats produced matching canonical pose fingerprints and feature vectors within floating-point tolerance (absolute tolerance 1e-8). This tests consistent processing, not manual validation of the interval or geometry. The new epoch-40 PyTorch predictions for this recording were correctly rejected under the default beam-quality requirement: no left-top beam observations met likelihood 0.9. The implementation did not substitute guessed beam coordinates or silently relax the threshold.

Real inputs, output tables, logs, and the six-recording synthetic CLI demo are retained under ignored `local-projects/kinematics-reuse-check` and `local-projects/kinematics-demo`, not distributed as new study results.

## Environment and hardware exercised

Local ARM64 Python 3.10 environment: NumPy 1.23.5, pandas 2.2.3, SciPy 1.15.2, scikit-learn 1.6.1, PyTables 3.8.0, joblib 1.4.2, PyTorch 2.6.0. Optional attribution checks used Captum 0.8.0 from a temporary local install without modifying the user's Conda environment.

A small GRU forward/backward pass succeeded on this Mac's MPS device outside the execution sandbox. Full study GRU training and attribution were tested on CPU only. CUDA, Windows execution, a fresh Conda solve of `environment.yml`, and multi-animal DLC inputs have not been validated. PyTorch is optional for extraction/feature classification. Pose-model training and GPU conversion have separate validation records under `RotatingBeam/DLC-Network`; this document does not establish their status.

Before scientific use, check beam calibration, traversal boundaries, pose identity, joint-angle conventions, and stance/swing detection against representative manually reviewed recordings. Include falls and poor tracking, not just successful traversals. Preserved feature names do not make v2 definitions numerically interchangeable with the thesis outputs; see [CHANGES_FROM_THESIS.md](CHANGES_FROM_THESIS.md).

## Folder relocation check — 16 November 2026

The workflow moved intact under `RBkinematics-GRUclassifier`; the `rbkinematics` package name is unchanged. All **9 tests** passed from the new path, including the synthetic end-to-end CPU GRU and eight feature-classifier checks. Documentation paths were updated. This relocation did not change executable algorithms or establish new biological accuracy. Captum was not installed for this particular rerun.

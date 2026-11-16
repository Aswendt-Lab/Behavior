# Run the reusable Python workflow

Run these commands from the `Behavior` repository root. Paths to prediction files inside a manifest are resolved relative to that manifest, independently of the terminal's working directory. No original study folders or animal IDs are required.

## Install

Create an independent environment:

```bash
conda env create -f RotatingBeam/Kinematics/RBkinematics-GRUclassifier/environment.yml
conda activate rb-kinematics
```

Alternatively, in an existing Python 3.10+ environment:

```bash
python -m pip install -r RotatingBeam/Kinematics/RBkinematics-GRUclassifier/requirements.txt
```

Extraction and feature classification do not need DLC or PyTorch. HDF5 reading needs PyTables. For the optional GRU, install PyTorch using the [official platform selector](https://pytorch.org/get-started/locally/). The implementation was exercised with PyTorch 2.6.0 on this Mac; CUDA has not been tested. Add `captum` only for `gru --attributions`.

## Prepare recordings

Copy [examples/manifest.csv](examples/manifest.csv) and replace its example paths/metadata. It is a template, not a real dataset. Required columns:

| Column | Meaning |
| --- | --- |
| `video_id` | Unique output ID using letters, digits, dots, underscores, and hyphens. |
| `dlc_file` | Standard single-animal DLC CSV (three header rows) or HDF5 prediction table. Use one format per recording. |
| `fps` | Actual recording FPS, a positive number; never inferred from filenames or guessed. |
| `animal_id` | Stable ID across that animal's trials and time points. |
| `group`, `timepoint` | Your study labels; optional for extraction. `group` is mandatory for classifier training. |
| `split` | Blank for extraction alone. For classifier training: `train`, `validation`, or `test`. Every animal must stay in one partition. |
| `scorer` | Optional exact scorer name, required only if a table contains multiple scorers. |

All 19 original landmark names are required, but their input column order may differ. See the [DLC landmark list](../../DLC-Network/README.md). Low-confidence/missing beam endpoints cause a clear per-recording failure rather than an invented calibration. Multi-animal DLC tables need conversion before use.

## Extract kinematics

All defaults are visible in [examples/config.json](examples/config.json). To create another editable copy:

```bash
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py init-config my-config.json
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py extract --manifest my-manifest.csv --config my-config.json --output local-projects/my-kinematics
```

Check beam length, finish distance, direction (`left_to_right` or `right_to_left`), likelihood cutoffs, event rules, and step-detection parameters against the recording setup. Set `select_traversal` to `false` to analyze all supplied frames explicitly. There is no hidden fallback when automatic start detection fails.

The output directory must not already exist. Individual input failures are recorded while remaining videos continue; the command exits with status 1 if any recording fails, or status 2 for an invalid invocation/configuration. A successful batch exits 0.

| Output | Contents |
| --- | --- |
| `features.csv` | One row per recording, metadata/status and 221 named features. Missing measurements remain blank/NaN. |
| `quality.csv` | Per-landmark confidence acceptance and missing-coordinate fractions over the selected interval. |
| `provenance.json` | Resolved inputs, SHA-256 checksums, settings, package versions, scorer, calibration, selected frames, and termination reasons/errors. |
| `feature_names.json` | Ordered feature schema. |
| `<video_id>/preprocessed_crop.csv` | Beam-relative coordinates in cm, retaining original likelihoods and frame indices; GRU input. |
| `<video_id>/preprocessed_nan_crop.csv` | The same interval with rejected coordinates masked; feature-calculation input. |
| `<video_id>/angles.csv` | Six internal joint angles in degrees, indexed by original frame. |
| `<video_id>/steps.csv` | Complete detected stance-to-stance cycles, timings, stride lengths, and original frame indices. |
| `<video_id>/events.json` | Calibration, selection, and supported hind-paw drop intervals. |

Inspect quality and events before using features. Fractions do not prove that confident coordinates are anatomically correct. Review angle/step examples against the video. The precise v2 definitions and changes are in [CHANGES_FROM_THESIS.md](CHANGES_FROM_THESIS.md).

## Feature-based classifiers

For training, provide all three explicit partitions and each class in each partition. No animal, repeated recording path, or matching exported pose fingerprint may cross partitions. Class labels are read from your table; no stroke groups are hard-coded.

```bash
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py classify --features local-projects/my-kinematics/features.csv --output local-projects/my-classifiers --models rf logistic
```

Available models: `rf svm mlp perceptron logistic knn radius nb`. RF defaults to 2,000 trees; KNN requires at least five training recordings. Use `--seed` to record a different seed. Median imputation and scaling fit on training data only; completely absent training features are imputed to zero and listed in the report. Model choice uses validation balanced accuracy, then weighted F1; only the chosen model is evaluated on test data. It is not refitted on the test data.

Outputs are `model.joblib` (pipeline and schema), `metrics.json`, `test_predictions.csv`, and, for RF, `feature_importance.csv`. Test metrics are per recording, so mice with more trials contribute more observations. Use animal-level summaries/statistical analysis appropriate to your study before drawing biological conclusions.

Apply a fitted model to newly extracted recordings without retraining:

```bash
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py predict --model local-projects/my-classifiers/model.joblib --features local-projects/new-kinematics/features.csv --output local-projects/new-predictions.csv
```

Only load trusted model artifacts; joblib uses Python serialization. Keep the same feature-definition version and recording configuration when applying a trained model.

## Coordinate-based GRU

Use the extraction output table with the same animal-separated partitions. Windows are built within each partition, never split across it:

```bash
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py gru --features local-projects/my-kinematics/features.csv --output local-projects/my-gru --device cpu
```

Select `--device mps` for Apple GPU or `--device cuda` for NVIDIA after checking device availability. A tiny forward/backward pass was tested on MPS; full study training and Captum attribution on MPS/CUDA have not been validated.

Options include `--epochs 100`, `--batch-size 128`, `--episode-frames 100`, `--overlap-frames 80`, `--target-fps`, and `--seed 42`. Default resampling FPS is derived from training recordings only. Unfiltered trajectories must contain finite coordinates and likelihoods; rejected/missing raw trajectories need review rather than automatic fabrication. Videos too short for one complete window are listed, and training fails if a partition loses a class.

The GRU uses training-only standardization, three likelihood bands, weighted training sampling, and all validation/test batches, including the final partial batch. The best validation checkpoint is saved as `best.pt`, including model weights, scaler arrays, class labels, landmark order, FPS, and window settings. Other outputs: `episodes.csv`, `history.csv`, `metrics.json`, `test_windows.csv`, and per-video aggregated `test_videos.csv`. Overlapping windows are not independent biological samples. Optional `--attributions` writes signed Integrated Gradients by class, landmark, and coordinate; it requires Captum and was exercised on CPU in the synthetic test.

Apply the fitted GRU and its saved scaler/FPS/window settings to newly extracted recordings:

```bash
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py gru-predict --model local-projects/my-gru/best.pt --features local-projects/new-kinematics/features.csv --output local-projects/new-gru-predictions.csv --device cpu
```

This exports one prediction per video by averaging its window probabilities. Recordings shorter than a complete episode receive a `too_short` status and no prediction. Class labels or training splits are not required for inference.

## Try the complete workflow without study data

```bash
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/examples/create_demo.py local-projects/kinematics-demo
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py extract --manifest local-projects/kinematics-demo/manifest.csv --output local-projects/kinematics-demo/results
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py classify --features local-projects/kinematics-demo/results/features.csv --output local-projects/kinematics-demo/models --models rf logistic --trees 20
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py gru --features local-projects/kinematics-demo/results/features.csv --output local-projects/kinematics-demo/gru --device cpu --epochs 1
python -m unittest discover -s RotatingBeam/Kinematics/RBkinematics-GRUclassifier/tests -v
```

Choose new output directories if the demo has already been run. The generated data are synthetic and their classifier scores do not measure scientific performance. The new environment recipe has not been solved/reinstalled on every platform; see [VALIDATION.md](VALIDATION.md) for checks actually performed.

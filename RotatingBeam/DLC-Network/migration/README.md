# Porting the refined Rotating Beam project

[Network overview](../README.md) · [Recorded Intel environment](../DLC-RB-refined.yml)

The supplied Intel Mac environment is recorded as the environment used for training and evaluation. Its YAML omits pip-installed packages, including DLC and TensorFlow, so it is not a complete lock file. Keep it as provenance rather than using its old `prefix` on a new machine.

## Two supported migration goals

For the existing 175,000-iteration predictions, keep the TensorFlow checkpoint and use a compatible TensorFlow-enabled DLC installation. The repository's [inference subset](../RotatingBeam3.1/README.md) preserves those weights. Establish a short-video baseline before attempting GPU acceleration; CPU inference is a useful fallback. Installation and checkpoint restoration remain unverified here.

For future training and inference across Apple Silicon, Linux, and Windows, use DLC 3's PyTorch backend. This reuses the manually annotated images but trains a **new model**, rather than converting the TensorFlow checkpoint. Old validation results do not establish the new model's accuracy. DLC documents existing-label reuse and engine switching in its [PyTorch guide](https://deeplabcut.github.io/DeepLabCut/docs/pytorch/user_guide.html).

## Prepare a working copy

Run from the repository root with Python containing `pandas`, `tables`, and `pyyaml`:

```bash
python RotatingBeam/DLC-Network/migration/prepare_project.py \
  /path/to/RotatingBeam3.1-Sebastian_Kloubert-2020-07-12_refined \
  local-projects/RotatingBeam-PyTorch
```

The script validates image references, scorer, and landmarks before copying; refuses an existing destination; copies labeled data and available videos; normalizes mixed string/tuple annotation indices to path components; regenerates matching CSVs; sets `engine: pytorch`; and rewrites video references relative to the working copy. The new task name is `RotatingBeamPortable`, avoiding a DLC 3.0rc6 dataset-loader bug that truncates filenames containing the dot in `RotatingBeam3.1`. It does not copy legacy models, evaluation results, or training splits. It records missing original recordings in `migration-report.json`. Missing recordings prevent re-extraction or analysis of those recordings, but the existing labeled images remain usable for training. Review their crop/orientation provenance before extracting replacement frames.

The downloaded project was checked locally: **18 annotation tables, 1,179 rows, 19 landmarks, and no missing referenced training images**. Six label folders have no corresponding source video in the supplied `videos` directory. These are archive observations, not DLC training/evaluation results. Additional machine-label files are copied for provenance; only `CollectedData*.h5` tables are normalized as manual annotations.

The generated working copy is ignored by Git. Preserve the source archive and its training split metadata separately for historical comparisons. When moving the working copy between operating systems, set its `config.yaml` `project_path` to the new absolute project directory; label indices and video references remain relative. No single absolute project path works unchanged on every OS.

## Install on the target hardware

Use a separate native environment on each platform. This is a starting recipe, not a tested lock file:

```bash
conda create -n rb-pytorch python=3.11 pip ffmpeg pytables pyyaml pandas
conda activate rb-pytorch
```

On Apple Silicon or a CPU-only machine:

```bash
python -m pip install torch torchvision
python -m pip install "deeplabcut>=3,<3.2"
```

On an NVIDIA machine, install the appropriate `torch`/`torchvision` CUDA wheels using the [PyTorch installer](https://pytorch.org/get-started/locally/), then install the same DLC version. Select wheels compatible with the specific GPU and driver, especially for newer architectures. On Windows, use PowerShell/Anaconda Prompt and native paths; WSL2 is another option. Add DLC's `gui` extra if needed.

Check the actual device before training:

```python
import torch
print(torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("MPS:", torch.backends.mps.is_available())
```

Use `mps` for Apple GPU, `cuda` for NVIDIA, or `cpu`. Select it explicitly in the generated `pytorch_config.yaml` when automatic selection does not choose the intended device. Begin with a small batch and zero data-loader workers for a portable smoke test. Hardware support does not guarantee every model operation supports MPS; test the chosen architecture first. See the [DLC installation guide](https://deeplabcut.github.io/DeepLabCut/docs/installation.html) for backend options.

## Train and validate a new model

After setting the copied configuration's `project_path`, use DLC 3's standard API:

```python
from pathlib import Path
import deeplabcut

config = str(Path("local-projects/RotatingBeam-PyTorch/config.yaml").resolve())
deeplabcut.create_training_dataset(config, Shuffles=[1], net_type="resnet_50")
# Inspect the generated pytorch_config.yaml: device, batch size, workers, epochs.
# First run a short smoke test using a small epoch count in that file.
deeplabcut.train_network(config, shuffle=1)
deeplabcut.evaluate_network(config, Shuffles=[1], plotting=True)
```

This creates a new split. It does **not** reproduce historical shuffle 7. For scientific model comparison, construct and record common train/test indices or a video/animal-separated holdout before training either model. Keep that holdout out of checkpoint selection. Check pixel errors, low-likelihood predictions, paw slips, and beam landmarks, followed by speed and hind-limb-drop agreement against manual scoring. Retain the downstream likelihood threshold of 0.9 when comparing with the historical analysis.

Only after validation, analyze a new short video with the new shuffle, export CSVs, and inspect the overlay. Test loading that same PyTorch checkpoint on each intended device. Capture `python -m pip freeze` and `conda env export --no-builds` per platform; record DLC/PyTorch versions, accelerator, split, training settings, and checkpoint hash. Do not commit the generated datasets or checkpoints as ordinary source files.

## Local execution results

The preparation script was run against the supplied archive. All 1,179 coordinate rows were checked against the source after conversion and remained numerically identical, including missing values.

The existing local ARM64 `DEEPLABCUT` environment reports DLC 3.0.0rc6, PyTorch 2.6.0, torchvision 0.21.0, and tensorflow-macos 2.12.0. DLC imports and MPS detection work outside the agent sandbox. The earlier Qt `neon` error and unavailable MPS report were sandbox artifacts, not evidence of a broken native installation.

Completed checks:

- Shuffle 90: one epoch on MPS, using 19 training frames and one test frame; training and DLC evaluation completed.
- Restored that MPS-trained checkpoint on CPU and analyzed a 16-frame video clip. HDF5 and CSV output contained 16 rows and 57 columns (19 landmarks times x/y/likelihood).
- These checks validate execution and checkpoint portability, not tracking accuracy. The tiny smoke model is not suitable for behavioral analysis. CUDA execution has not been tested.

An external 312-frame example revealed weaker tracking at epoch 40 than the original TensorFlow checkpoint, including missing beam landmarks and lower confidence coverage. Matching frame counts, image dimensions, and byte-identical source videos ruled out input-video differences in that comparison. The development holdout metrics alone do not establish equivalence; use the original validated workflow until replacement-model validation is complete. Completing more epochs is not a demonstrated remedy for this result.

The authorized full run uses `train_portable.py`, with 200 epochs, batch size 4, MPS, checkpoints every 10 epochs, and automatic final evaluation at likelihood cutoff 0.9:

```bash
conda activate DEEPLABCUT
python RotatingBeam/DLC-Network/migration/train_portable.py \
  local-projects/RotatingBeam-PyTorch --device mps --epochs 200
```

Shuffle 1 uses all 1,179 frames: 1,122 for training, and all 57 frames of `PB_T3_4_4_P3_RotatingBeam_1cropped` for testing. This is a video-separated split, not a documented animal-separated holdout or the historical shuffle 7. The exact frame order and indices are saved in `portable-split.json`. Test metrics guide development; independent behavioral validation remains necessary.

Read `local-projects/RotatingBeam-PyTorch/training-status.json` for the current run state and `local-projects/run-logs/full-training.log` for progress. The local run's package versions are recorded in `local-projects/run-logs/pip-freeze.txt`. The script refuses to replace an existing shuffle 1; to resume, pass `--resume /absolute/path/to/snapshot.pt`. Full-run completion and accuracy must be assessed from its outputs, not inferred from the smoke test. Moving to a newer DLC release still requires rerunning these checks.

# Rotating Beam networks

[Repository overview](../../README.md) · [Rotating Beam](../README.md) · [Published methods](METHODS.md)

This folder keeps the original Intel/TensorFlow model and the selected GPU model as **different trained variants**. The GPU model now uses the recovered deNBI **shuffle 9 / 150000** checkpoint, trained for additional recording views. Its adaptation preserves the trained weights; no new training was performed here.

| Version | Folder / configuration | Model and use |
| --- | --- | --- |
| Original refined network, tested on Intel Mac Pro | [RotatingBeam3.1](RotatingBeam3.1/README.md), [config.yaml](RotatingBeam3.1/config.yaml) | TensorFlow ResNet-50, **shuffle 7 / 175000**; historical reproduction |
| Current ARM / NVIDIA GPU model | [RotatingBeam3.1-GPU](RotatingBeam3.1-GPU/README.md), [config.yaml](RotatingBeam3.1-GPU/config.yaml) | PyTorch adaptation of deNBI ResNet-50, **shuffle 9 / 150000**; broader recording angles |

Both track the same 19 named landmarks and retain training fraction **0.95**. Their weights and training histories differ. Do not expect coordinate-identical results when comparing different shuffles. The GPU project is named **RotatingBeamGPU**; its original project/author/checkpoint attribution remains in `source_model` and [SOURCES.json](RotatingBeam3.1-GPU/SOURCES.json).

The folder name `RotatingBeam3.1-GPU` is retained for continuity; it now contains only the shuffle-9 GPU checkpoint. Earlier shuffle-7 GPU instructions and weights are superseded. The separate `RotatingBeam3.1` folder remains the original Intel model.

## Current GPU model: ARM / NVIDIA

On the existing tested M1 environment, run from the repository root:

```bash
conda activate DEEPLABCUT
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/install_dlc_adapter.py --device mps
python -m deeplabcut
```

Run the installer once per environment or after moving the checkout/changing the selected device. Fully quit an already-running DLC session before using a newly installed hook. In Open Project, choose **`RotatingBeam3.1-GPU/config.yaml`**, then select **shuffle 9**, training fraction **0.95**, **PyTorch**. Use Analyze Videos and Create Labeled Videos normally. Do not select shuffle 7 in this GPU project; use the original project for that historical model.

Alternatively, the direct launcher opens this project and automatically selects its declared default shuffle:

```bash
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/launch_dlc.py --device mps
```

For NVIDIA, use `--device cuda` in a CUDA-enabled PyTorch/DLC environment. The same model is used on ARM and NVIDIA; they do not need separate trained weights. No installed DLC source files are patched. The installer adds a lazy registration hook for the faithful custom graph. Without either the installed hook or the direct launcher, stock DLC does not know this graph's class names.

| Target | Setup recipe | Device |
| --- | --- | --- |
| Apple Silicon ARM / macOS | [environment-ARM.yml](RotatingBeam3.1-GPU/environment-ARM.yml) | `mps` |
| NVIDIA GPU / Linux or Windows, with Intel or AMD host CPU | [environment-NVIDIA.yml](RotatingBeam3.1-GPU/environment-NVIDIA.yml) | `cuda` |

The recipes provide standalone inference dependencies. GUI use additionally needs DeepLabCut with its PyTorch and GUI dependencies; reuse the working `DEEPLABCUT` environment when available. Follow the [installation instructions](RotatingBeam3.1-GPU/README.md#installation) and [Windows notes](RotatingBeam3.1-GPU/README.md#windows). `auto` chooses CUDA then MPS; **there is no automatic CPU fallback**. Explicit `--device cpu` is available.

The original TensorFlow source checkpoint was trained for **150000 iterations**. The native DLC `snapshot-000.pt` uses 000 only as a packaging index; it is not a newly trained model. The optional standalone runner reads [inference.yaml](RotatingBeam3.1-GPU/inference.yaml), while [config.yaml](RotatingBeam3.1-GPU/config.yaml) is the DLC GUI project.

## Video-by-video checks and limits

Download the [eight example recordings, labeled videos and reproducible verification results](examples/README.md).

The five user-tested shuffle-9 recordings (PB1, PB2, PB BL Trial1, SP, SR) were compared to historical outputs across **1970 frames / 37430 landmark-frame predictions**. The source videos are identical; CSV/HDF5 and full-prediction exports agree. Historical checkpoints were shuffle 7, 8, or 9 depending on the recording. Typical median disagreement is 1.9–3.2 pixels against different historical trained variants, and 0.143 pixels against the historical shuffle-9 SP result.

The worst-frame review supports broader default use: inspected shuffle-9 predictions correct several historical reflection/background/orientation errors, and traversal start/end sanity checks remain close. Full 373-frame TensorFlow/MPS comparison on SP and selected difficult-frame comparisons on the other four videos pass the unchanged numerical gates. See [validation and per-video results](RotatingBeam3.1-GPU/runtime/VALIDATION.md).

This is not a manually annotated accuracy evaluation. Some paw predictions have lower confidence/coverage than older variants; filtering may leave more missing paw data. SP right-beam landmarks have median likelihoods around 0.67–0.68, despite the corrected snout tracking. Inspect labeled videos, retain quality checks, and verify calibration and downstream kinematics. A confidence threshold is not an accuracy guarantee. Use **0.6 for visual inspection** and the existing **0.9 analysis cutoff**; exported predictions are not discarded by the display cutoff.

**Apple MPS is tested. CUDA, Windows, and the newer server DLC version remain unvalidated.** The CUDA path enforces FP32/IEEE arithmetic, but requires target-machine parity testing before production use.

## Original network: Intel Mac Pro

The original [RotatingBeam3.1](RotatingBeam3.1/README.md) checkpoint data/index match the supplied `RotatingBeam3.1-Sebastian_Kloubert-2020-07-12_refined` download byte for byte. It retains shuffle **7**, training fraction **0.95**, and checkpoint **175000** for historical reproduction.

The user reports successful testing on **Mac Pro (Late 2013), macOS Monterey 12.7.6, 3 GHz 10-core Intel Xeon E5, 128 GB 1066 MHz DDR3 RAM**. The screenshot does not establish a GPU model or exact software versions. This is the inference machine, separate from the thesis's original training server.

Use the existing TensorFlow-compatible DLC installation, open its [config.yaml](RotatingBeam3.1/config.yaml), and select shuffle **7**. Follow the [original project instructions](RotatingBeam3.1/README.md) and [illustrated preparation/GUI guide](HOWTO.md). [environment-Intel.yml](RotatingBeam3.1/environment-Intel.yml) is the supplied training/evaluation software record; it omits DLC/TensorFlow/pip dependencies and is not a complete installer.

## Source and licenses

Kloubert S, Aswendt M, Wieters F (2020). *Automated movement analysis of mouse beam walking using neural networks*. G-Node. [DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/).

The original model and source material retain **CC BY-NC 4.0**. The selected shuffle-9 follow-up training is documented in the supplied deNBI backup from November 2022; do not treat the 2020 archive or its reported validation as validation of this later model. The GPU runtime/adapter use **LGPL v3**, with [source and license notices](RotatingBeam3.1-GPU/runtime/NOTICE.md). [Published methods](METHODS.md) retain the thesis context separately.

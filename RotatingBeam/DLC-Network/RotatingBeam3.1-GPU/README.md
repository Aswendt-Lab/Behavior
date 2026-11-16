# RotatingBeamGPU — shuffle 9 for ARM / NVIDIA

[Network selection](../README.md) · [Original Intel model](../RotatingBeam3.1/README.md) · [Validation](runtime/VALIDATION.md) · [Provenance](SOURCES.json)

The default is now the recovered **deNBI shuffle 9 / 150000** ResNet-50, trained in November 2022 with additional SP recording views. All 269 TensorFlow checkpoint tensors were adapted to a matching PyTorch graph **without new training**. This replaces the earlier shuffle-7 GPU default; the original Intel/TensorFlow shuffle-7 model remains separately available for reproduction.

Project identity: **RotatingBeamGPU / Behavior / Nov16**, engine **PyTorch**, **shuffle 9**, training fraction **0.95**, 19 landmarks. Source project/author/date/checkpoint attribution is retained in `source_model`, the snapshot metadata, and [SOURCES.json](SOURCES.json).

The folder name `RotatingBeam3.1-GPU` is retained for continuity; it now contains only the shuffle-9 GPU checkpoint. Earlier shuffle-7 GPU instructions and weights are superseded. The separate `RotatingBeam3.1` folder remains the original Intel model.

## Open in DeepLabCut

From the repository root, using the existing tested M1 environment:

```bash
conda activate DEEPLABCUT
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/install_dlc_adapter.py --device mps
python -m deeplabcut
```

Run the installer once per environment, or again after relocating the checkout or selecting a different device. Fully quit an existing DLC session after installing the hook. Open this folder's **[config.yaml](config.yaml)** and select **shuffle 9**, training fraction **0.95**, **PyTorch**. Enable CSV export in Analyze Videos when needed; inspect Create Labeled Videos output. Leave dynamic cropping disabled.

The direct launcher automatically loads this project and selects `default_shuffle: 9`:

```bash
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/launch_dlc.py --device mps
```

The installer adds `rotatingbeam_gpu_adapter.pth` to the active environment. Its lazy hook registers the custom graph when DLC imports; unrelated Python commands do not load DLC. No installed DLC source files are patched. Remove it with `install_dlc_adapter.py --uninstall`, then restart Python. Without the hook or launcher, standard DLC does not know this project's custom graph. This follows [DLC's model registration mechanism](https://deeplabcut.github.io/DeepLabCut/dev/main/developer-guides/custom_models/).

This is an inference project, not a new training dataset: training/evaluation against labeled frames requires the original training material. The source checkpoint was trained to **150000 iterations**; native `snapshot-000.pt` uses 000 as a packaging index, not an epoch/training claim.

## Files

```text
RotatingBeam3.1-GPU/
├── config.yaml                 # DLC project; default_shuffle: 9
├── launch_dlc.py               # Opens the declared default in DLC
├── install_dlc_adapter.py      # Enables normal python -m deeplabcut startup
├── environment-ARM.yml
├── environment-NVIDIA.yml
├── inference.yaml              # Optional standalone runner settings
├── SOURCES.json
├── SHA256SUMS
├── runtime/
├── training-datasets/iteration-0/UnaugmentedDataSet_RotatingBeamGPUNov16/metadata.yaml
└── dlc-models-pytorch/iteration-0/RotatingBeamGPUNov16-trainset95shuffle9/
    ├── test/pose_cfg.yaml
    └── train/
        ├── pytorch_config.yaml
        ├── snapshot-000.pt
        └── snapshot-000.json
```

There is one distributed GPU checkpoint. Changing a shuffle number or renaming a checkpoint does not change its learned model. The setup helper checks that the config, selected folder, snapshot provenance, and landmark order agree. Old source-7 GPU work is preserved in ignored local storage, not mixed into the current project.

## Installation

The tested environment is the existing native ARM `DEEPLABCUT` installation: DLC **3.0.0rc6**, PyTorch **2.6.0**. Reuse it when available. For a fresh environment, the hardware YAML files provide the standalone runtime dependencies; **DLC and its GUI are installed separately** using the [official guide](https://deeplabcut.github.io/DeepLabCut/docs/installation.html). Fresh recipe reconstruction and other DLC releases have not been independently validated.

For Apple Silicon ARM:

```bash
conda env create -f RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/environment-ARM.yml
conda activate rb-arm
python -m pip install "torch==2.6.0"
```

For NVIDIA on Linux/Windows:

```bash
conda env create -f RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/environment-NVIDIA.yml
conda activate rb-nvidia
```

Install CUDA-enabled PyTorch >=2.6 with the [official selector](https://pytorch.org/get-started/locally/), choosing a build for the GPU, driver, and OS. Choose NVIDIA regardless of Intel/AMD host CPU. Add DLC GUI dependencies for GUI use, or use an existing suitable DLC environment. The same trained checkpoint works with either backend; no separate NVIDIA training is required. ARM here means Apple Silicon/macOS.

`--device auto` chooses CUDA, then MPS, and fails if neither is available. A requested unavailable GPU also fails. **No automatic CPU fallback occurs**; use `--device cpu` explicitly. The installer/launcher saves an explicit native-DLC device. The adapter enforces strict FP32/IEEE settings before CUDA forward execution, including ordinary DLC startup; TF32/FP16 are not enabled as shortcuts.

## Windows

Use a Windows DLC/PyTorch environment with CUDA, not a macOS environment export. In Anaconda PowerShell Prompt, from the repository root:

```powershell
conda activate YOUR_DLC_ENVIRONMENT
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/install_dlc_adapter.py --device cuda
python -m deeplabcut
```

After restarting DLC, open this folder's `config.yaml` and select **shuffle 9**. Or use `launch_dlc.py --device cuda` to open it directly. CPU-only Windows requires CPU PyTorch and explicit `--device cpu`. No DirectML or Intel GPU backend is provided.

**Windows, NVIDIA CUDA, and the server's DLC 3.0.0rc14 / PyTorch 2.11.0+CUDA13 remain unvalidated.** Run the matched-checkpoint parity comparison on the target runtime before a production batch. MPS success does not establish CUDA performance or compatibility with every DLC release.

## Optional standalone analysis

`config.yaml` is the DLC GUI project. Separate [inference.yaml](inference.yaml) settings locate the same native checkpoint relative to that file:

```bash
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/infer.py \
  --config RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/inference.yaml \
  --video "/absolute/path/to/beam_video.mp4" \
  --output local-projects/beam-gpu-results \
  --device mps
```

For NVIDIA use `--device cuda`. Multiple paths can follow `--video`; quote paths containing spaces and choose a new output directory. No resizing, mirroring, or extra cropping is performed. Smaller batches can help with memory. CLI options override runner settings; `--no-labeled-video` disables rendering.

Outputs are DLC-style CSV, HDF5 (`df_with_missing`), optional labeled MP4, and `run.json` with actual device, model/video hashes, dimensions, frames, FPS, and timing. Native DLC uses the new `RotatingBeamGPU` scorer identity; standalone output retains the source shuffle-9 scorer. Both use the same landmark names and trained values.

## Quality and video-by-video verification

Download the [eight example recordings, labeled videos and reproducible verification results](../examples/README.md).

User shuffle-9 outputs for PB1, PB2, PB BL Trial1, SP, and SR were compared over **1970 frames / 37430 landmark-frame observations**. All source videos match the historical recordings. CSV/HDF5 and full-prediction exports agree. Historical models vary: PB1/PB2 used shuffle 7, Trial1/SR used shuffle 8, and SP used shuffle 9. Coordinate differences between trained variants are not conversion errors.

Inspected large disagreements generally correct historical reflection/background/wrong-orientation assignments. The previously observed SP snout false detection falls from 300/373 frames with shuffle 7 to **0/373** in its flagged apparatus ROI with shuffle 9. The original shuffled model's behavior is preserved, not artificially filtered to obtain that result.

Full 373-frame matched TensorFlow/MPS verification on SP passed (maximum all-point coordinate difference **0.000068151 pixels**, maximum likelihood difference **0.000002683**). **68 selected frames** from the other four user-tested videos, including uniform samples and worst historical disagreements, also passed; this is a selected-frame check, not a full TensorFlow rerun of those four videos. See [validation](runtime/VALIDATION.md) for complete scope and per-video findings.

**Confidence and downstream limits:** some hind-paw/left-paw predictions have lower confidence than older models. Missing paw data may increase at the same 0.9 analysis threshold. SP right-beam median likelihoods are around **0.67–0.68**; only 31/373 frames exceed 0.9 per right landmark, although the static-beam calibration sanity check succeeds using confident observations. Inspect calibration and missing-data quality. More displayed labels do not establish greater accuracy.

Use **0.6 for visual inspection**, **0.9 for the existing analysis workflow**. Display cutoffs (including the user's p95 videos) do not discard CSV/HDF5 predictions. Do not lower analysis thresholds to conceal a model's uncertainty. Downstream feature/classifier accuracy still needs validation for the selected model; no manually labeled anatomical or behavioral ground truth was supplied here.

Compare a target against the **same shuffle-9 TensorFlow checkpoint and identical input frames**:

```bash
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/compare.py --reference /path/to/shuffle9-tensorflow.h5 --candidate /path/to/shuffle9-gpu.h5 --report local-projects/shuffle9-parity.json
python -m unittest discover -s RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/tests -v
```

Default numerical gates are ≤0.1 pixels for jointly confident coordinates and ≤0.0001 likelihood difference, with frame/landmark identity and finite values checked. Passing does not establish anatomical accuracy on arbitrary setups.

## Source and license

The original project attribution is Kloubert S, Aswendt M, Wieters F (2020), *Automated movement analysis of mouse beam walking using neural networks*, [DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/). The selected follow-up shuffle-9 weights and November 2022 training records came from the supplied deNBI backup; they are not claimed to be the original 2020 selected shuffle-7 checkpoint.

Weights retain **CC BY-NC 4.0** provenance; runtime/adapter/launcher code uses LGPL v3 with TF-Slim attribution. See [notices](runtime/NOTICE.md), [SOURCES.json](SOURCES.json), and [conversion/packaging instructions](runtime/README.md). From this folder on macOS, verify the packaged weights/metadata with `shasum -a 256 -c SHA256SUMS`.

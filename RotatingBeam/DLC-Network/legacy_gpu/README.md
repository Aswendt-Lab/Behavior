# Original Rotating Beam weights on Apple GPU and CUDA

[Network overview](../README.md) · [Original model](../RotatingBeam3.1/README.md) · [Source and licenses](NOTICE.md)

This is a **weight-preserving, inference-only port** of the original TensorFlow ResNet-50 checkpoint to PyTorch. All 269 TensorFlow tensors are mapped, including learned BatchNorm statistics and both pose heads. There is no retraining. This is different from the unsuccessful new `RotatingBeamPortable`/epoch-130 estimator.

The MPS implementation was tested on the full 312-frame reference video. It completed in **23.35 seconds (13.36 fps)**, including decoding and a labeled-video output, versus **128.15 seconds** for the TensorFlow CPU run: approximately **5.5× faster** for this recording. Maximum coordinate difference from that fresh TensorFlow baseline was **0.000073 pixels** across all landmarks/frames; maximum confidence difference was **0.0000023**. Beam landmarks retained their original high confidence. See [VALIDATION.md](VALIDATION.md) for scope and the precision issue caught during testing.

## Use it on the current M1 Mac

From the repository root, reuse the existing environment:

```bash
conda activate DEEPLABCUT
```

The validated converted artifact is included in the repository (no conversion or retraining is needed):

```text
RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/snapshot-175000.pt
```

To analyze another video, choose a new output folder:

```bash
python RotatingBeam/DLC-Network/legacy_gpu/infer.py --weights RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/snapshot-175000.pt --video /absolute/path/to/video.mp4 --output local-projects/original-gpu-results --device mps --batch-size 8 --labeled-video
```

Multiple video paths can follow `--video`. Use smaller batches for larger images or less memory. `--pcutoff` changes only overlay visibility, not predictions; default 0.6. Input images are read at original dimensions without resizing, new cropping, filtering, or mirroring. The input should be the same prepared recording you would give the original DLC model.

The output is standard DLC-style three-header-row CSV, HDF5, optional labeled MP4, and `run.json` with source/checkpoint hashes, actual device, precision, frame count, dimensions, FPS, and timing. Outputs deliberately retain the original scorer/landmark identity; `run.json` identifies the PyTorch execution backend. Existing output folders are refused. `auto` selects CUDA, then MPS, and **does not silently fall back to CPU**; CPU must be requested explicitly.

This runner does not depend on DLC or TensorFlow during inference. It is not a native DLC 3 training checkpoint and should not be loaded as the new GUI PyTorch project. Use this command to run the faithful GPU implementation; its CSV/HDF5 outputs can be consumed by the [kinematics workflow](../../Kinematics/README.md).

## Install on another machine

The tested M1 environment can be reused as above. For a separate environment on Apple Silicon, a minimal setup is:

```bash
conda create -n rb-gpu python=3.10 pip
conda activate rb-gpu
python -m pip install "torch==2.6.0"
python -m pip install -r RotatingBeam/DLC-Network/legacy_gpu/requirements.txt
python -c "import torch; print(torch.__version__); print(torch.backends.mps.is_available())"
```

The final check must print `True` for Apple GPU use. This fresh-install recipe has not been independently reconstructed; the validated run used the existing M1 environment. For NVIDIA, install a CUDA-enabled PyTorch build for that machine using the [official selector](https://pytorch.org/get-started/locally/) in place of the Apple PyTorch command, or retain its working installed build. Then install the same runtime requirements. The runner also supports explicit `--device cpu`.

Keep the `legacy_gpu` source folder and the [bundled model folder](../RotatingBeam3.1-GPU/README.md) together in the checkout. All commands here are run from the repository root; quote video paths containing spaces. No user-specific project path or DLC GUI configuration is needed.

## Recreate the converted artifact once

This optional step reproduces the bundled artifact from the original weights. For normal analysis, use the included `.pt` file directly. Run conversion in the existing TensorFlow-capable environment:

```bash
python RotatingBeam/DLC-Network/legacy_gpu/convert.py --project RotatingBeam/DLC-Network/RotatingBeam3.1 --output local-projects/converted-original/original-175000.pt
```

The converter reads the source config/pose settings and the original 175000 data/index files, checks every tensor is mapped, and writes `.pt` plus a JSON provenance sidecar. It does not modify the source project. Its default source is the repository's original project, with shuffle 7 and 175000 iterations. Unsupported architectures, mismatched landmark order, extra tensors, and existing output artifacts cause errors instead of partial conversion. A working inference copy can also be supplied with `--project`.

TensorFlow and PyYAML are needed only for conversion; the tested converter used tensorflow-macos 2.12.0 and PyTorch 2.6.0. New target machines need only the converted artifact, this source folder, PyTorch, and the runtime dependencies in [requirements.txt](requirements.txt). Do not install an old TensorFlow stack into a modern CUDA environment merely to run this model.

## NVIDIA server target

The planned target supplied by the user is Ubuntu 24.04.5, RTX 6000 Ada with about 48 GiB VRAM, Python 3.10.20, PyTorch 2.11.0/CUDA 13.0, and DLC 3.0.0rc14. **CUDA execution has not yet been tested.** Apple GPU validation has priority; no SSH connection or server environment change was made.

Keep the server's existing PyTorch build and confirm its GPU access:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

From the repository checkout, the same bundled artifact can be run with CUDA:

```bash
python RotatingBeam/DLC-Network/legacy_gpu/infer.py --weights RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/snapshot-175000.pt --video /path/to/reference.mp4 --output /path/to/new-cuda-results --device cuda --batch-size 8 --labeled-video
```

Runtime dependencies are NumPy, pandas, OpenCV, and PyTables. If preparing another machine, install a suitable PyTorch build using the [official selector](https://pytorch.org/get-started/locally/) before the other dependencies. There is no torchvision, old CUDA, or DLC training dependency in this runner. On CUDA, the runner requests FP32/IEEE arithmetic and disables TF32 using the API appropriate to the installed PyTorch version; see [PyTorch precision settings](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices). FP16, TF32, and other approximations are not enabled without a separate parity test.

## Validate a target runtime before a batch

Compare a target result against a freshly generated TensorFlow CPU baseline on the **identical video and frames**. The old historical files can also be inspected, but this runtime's strict gate is intended for the fresh, matched baseline; the historical output differs slightly between legacy software versions/video encodings.

```bash
python RotatingBeam/DLC-Network/legacy_gpu/compare.py --reference /path/to/tensorflow-reference.h5 --candidate /path/to/gpu-result.h5 --report local-projects/gpu-parity.json
python -m unittest discover -s RotatingBeam/DLC-Network/legacy_gpu/tests -v
```

The comparison requires matching frame/column identity, finite raw outputs, maximum jointly confident coordinate error at most **0.1 pixels**, and maximum confidence error at most **0.0001**. Default confidence inclusion is 0.9. It reports all-point error too and exits nonzero if the gate fails. It does not turn likelihood into ground-truth accuracy. GPU speed and parity must be checked again after changing PyTorch, drivers, precision, batching, or runtime optimizations.

Direct CSV comparison on the same recording also passed: matching 312 frames, 57 data columns, and landmark order; maximum coordinate difference **0.000113 pixels** and maximum likelihood difference **0.0000023**. Each CSV matched its HDF5 at the stored precision. CSV decimal serialization explains the small difference from the HDF5 comparison.

The local passing GPU result is under `local-projects/faithful-gpu-port/mps-stable`; the CPU reference is under `local-projects/original-tf-baseline/full_video`. These generated files remain ignored by Git.

## Why a matching graph was necessary

The original TF-Slim graph places downsampling at the last unit of a block, uses output stride 16 with dilation, frozen learned BatchNorm, specific SAME/max-pool padding, stride-2 transposed heads, and the original location-refinement decoder. Substituting torchvision's ResNet or DLC's ResNet50-GN changes that function. This implementation preserves those details and tests dense maps and decoded coordinates.

Apple lists V1 TensorFlow networks as unsupported by its [TensorFlow Metal plugin](https://developer.apple.com/metal/tensorflow-plugin/). The PyTorch reimplementation avoids that legacy execution path while preserving trained weights. GPU conversion is not a claim of better tracking accuracy: it reproduces the working original model's behavior, including its known limitations and licensing.

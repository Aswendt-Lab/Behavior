# RotatingBeam3.1: original trained network for GPU inference

[Network overview](../README.md) · [Complete runtime instructions](../legacy_gpu/README.md) · [Validation](../legacy_gpu/VALIDATION.md)

This folder distributes the validated PyTorch conversion of the original **ResNet-50, shuffle 7, 175,000-iteration** model. All 269 TensorFlow tensors were preserved through conversion; the model was **not retrained**. It predicts the original 19 landmarks, including the four beam landmarks. This is the working original model, separate from the experimental `RotatingBeamPortable` retraining.

| File | Purpose |
| --- | --- |
| [snapshot-175000.pt](snapshot-175000.pt) | Converted weights and embedded architecture/provenance metadata; 98,559,672 bytes (94.0 MiB). |
| [snapshot-175000.json](snapshot-175000.json) | Readable metadata, landmark order, source checkpoint hashes, and conversion versions. |
| [SHA256SUMS](SHA256SUMS) | Integrity checks for both files. |
| [LICENSE](LICENSE) | Original model's CC BY-NC 4.0 license, retained for converted weights. |

## Analyze a video on Apple Silicon

Run from the Behavior repository root, using the tested M1 environment:

```bash
conda activate DEEPLABCUT
python RotatingBeam/DLC-Network/legacy_gpu/infer.py \
  --weights RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/snapshot-175000.pt \
  --video "/absolute/path/to/beam_video.mp4" \
  --output local-projects/beam-gpu-results \
  --device mps --batch-size 8 --labeled-video
```

Replace the video path and choose a **new output folder** for each run. Paths containing spaces must be quoted. Multiple paths may follow `--video`. Use the same prepared/cropped video geometry expected by the original network; the runner does not resize or crop it. Reduce `--batch-size` if memory is limited. No project configuration needs editing for this runner.

The output folder contains DLC-style CSV and HDF5 coordinates/likelihoods, a labeled MP4, and `run.json` recording the actual device, model hash, video identity, and timing. The original scorer name is retained. The overlay cutoff defaults to 0.6; `--pcutoff 0.9` changes visibility only, leaving exported predictions intact. Inspect the labeled video before downstream [kinematic analysis](../../Kinematics/README.md).

This checkpoint uses the accompanying standalone runner, rather than the DLC GUI's PyTorch model loader. Inference requires PyTorch and the [runtime dependencies](../legacy_gpu/requirements.txt), without TensorFlow or DeepLabCut. For a fresh machine, follow the [installation and platform instructions](../legacy_gpu/README.md#install-on-another-machine). CPU is available through `--device cpu`; automatic selection does not silently fall back to CPU.

## Validation and NVIDIA use

On the M1, the 312-frame reference video took **23.35 seconds (13.36 fps)** with labeled-video generation, versus **128.15 seconds** for the original TensorFlow CPU baseline. Maximum coordinate difference in HDF5 was **0.000073 pixels**. Direct CSV comparison also passed: maximum coordinate difference **0.000113 pixels**, maximum likelihood difference **0.0000023**, with matching headers and all 312 frames. CSV decimal serialization accounts for the small difference between these comparisons. This reproduces the original model's predictions; it does not establish accuracy on new recordings.

For NVIDIA, use the same command with `--device cuda` in a CUDA-enabled PyTorch environment. **CUDA execution remains unvalidated.** Follow the runtime's [parity check](../legacy_gpu/README.md#validate-a-target-runtime-before-a-batch) before processing a batch on a new GPU/software stack.

## Source, conversion, and license

Kloubert S, Aswendt M, Wieters F (2020). *Automated movement analysis of mouse beam walking using neural networks*. G-Node. [DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/).

Derived from the [original TensorFlow checkpoint](../RotatingBeam3.1/README.md), under **CC BY-NC 4.0**. Conversion changes tensor layouts and execution framework while retaining trained values, learned BatchNorm statistics, matching graph operations, and the original decoder. See the [conversion command](../legacy_gpu/README.md#recreate-the-converted-artifact-once) and [runtime source/license notices](../legacy_gpu/NOTICE.md). The runtime implementation has its own LGPL v3 license; the weights retain the original noncommercial terms.

To verify the distributed files on macOS:

```bash
cd RotatingBeam/DLC-Network/RotatingBeam3.1-GPU
shasum -a 256 -c SHA256SUMS
```

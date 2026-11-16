# Faithful RotatingBeamGPU runtime

[Current shuffle-9 project and usage](../README.md) · [Network selection](../../README.md) · [Validation](VALIDATION.md) · [Licenses](NOTICE.md)

The current model is the recovered deNBI **shuffle 9 / 150000** variant. This code reproduces its TensorFlow/TF-Slim ResNet-50 graph and original DLC decoder in PyTorch. `dlc_adapter.py` registers it for the native DLC project; the optional standalone runner reads `inference.yaml`. Both use the single packaged native checkpoint without retraining.

The graph preserves last-unit downsampling, output stride 16 with dilation, frozen BatchNorm statistics, learned gamma/beta, TensorFlow SAME/max-pool padding, transposed-convolution heads, and the original stride-8 location-refinement decoder. Substituting torchvision's standard backbone or a GroupNorm model changes that function.

## Recreate the adaptation

Optional: the validated artifact is included already. Use the completed deNBI source archive, **not** the separately retained Intel shuffle-7 subset. In a TensorFlow-capable environment, from the repository root:

```bash
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/convert.py --project "/path/to/networks/denbi/RotatingBeam3.1-Sebastian_Kloubert-2020-07-12_refined" --shuffle 9 --iterations 150000 --output local-projects/recreated-shuffle9/converted.pt
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/package_dlc.py --source local-projects/recreated-shuffle9/converted.pt --output local-projects/recreated-shuffle9/native/snapshot-000.pt
```

The converter reads every original checkpoint tensor and refuses missing/extra tensors or existing outputs. Packaging prefixes state-dictionary keys with `backbone.network.` and records provenance; trained values remain bit-identical. Native snapshot 000 is a packaging index, not the training iteration count. TensorFlow is required only for conversion; conversion used TensorFlow 2.12.0 and PyTorch 2.6.0 against a source graph saved by TensorFlow 2.9.1.

The converter also supports historical shuffles through explicit arguments. Its historical defaults target the bundled Intel shuffle-7 source, so use the complete command above to recreate the **current** default. Do not rename a source-7 result as source 9. `prepare_dlc.py` validates the declared default, original iteration count, landmark order, and packaged provenance before GUI setup.

## Precision and device selection

Inference uses FP32. Positive sigmoid values use `1 - sigmoid(-x)` to avoid a saturated-probability tie found during MPS validation. No trained values or numerical tolerances were changed. CUDA TF32 is disabled with the API appropriate to the installed PyTorch version. The native adapter applies this before CUDA forward execution even when DLC was launched normally in a new process, rather than assuming precision settings survive an earlier installer process.

`auto` selects CUDA, then MPS. Unavailable GPUs cause an error; CPU requires explicit `--device cpu`. Changes to precision, software versions, or GPU hardware require another parity check. NVIDIA/Windows execution remains pending validation.

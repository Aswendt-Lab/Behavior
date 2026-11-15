# Numerical and speed validation

Validation used the original shuffle-7, 175000-iteration weights, without retraining. Generated artifacts and raw videos remain under ignored `local-projects/faithful-gpu-port` and `local-projects/original-tf-baseline`.

## Full-video MPS result

Same 312-frame, 1650×274 video, 28.314729 FPS, decoded from the identical source file for both runtimes. Reference: TensorFlow 2.12 CPU/DLC 3.0.0rc6; candidate: the weight-preserving PyTorch 2.6.0 runtime on Apple Silicon MPS, batch size 8, FP32.

| Measurement | Result |
| --- | ---: |
| TensorFlow CPU analysis time | 128.15 s |
| MPS end-to-end time, including labeled MP4 | 23.35 s |
| MPS end-to-end throughput | 13.36 frames/s |
| Speedup for these timings | 5.49× |
| Median jointly confident coordinate error | 0.0000131 pixels |
| Maximum coordinate error, all 5,928 landmark/frame predictions | 0.0000725 pixels |
| Maximum confidence difference | 0.00000221 |
| Jointly confident pairs at cutoff 0.9 | 3,852 |
| Median confidence, each beam landmark | >0.9999 |
| Gate: confident max error ≤0.1 px and confidence max error ≤0.0001 | Passed |

TF timing comes from its stored analysis metadata; MPS timing includes decoding, inference, decoding of pose outputs, and overlay rendering, but excludes model loading and final CSV/HDF5 serialization. Model conversion is a one-time operation outside these timings. Neither speed figure establishes performance for larger images, different GPUs, or arbitrary batch sizes. This demonstrates numerical fidelity to the original model, not independently annotated tracking accuracy.

## Precision issue identified and corrected

The initial standard PyTorch sigmoid implementation produced one 0.599-pixel difference at frame 74, `beam_left_bottom`, and failed the original 0.1-pixel gate. Dense-map inspection found TensorFlow probabilities of 0.99998945 versus 0.99998939 at neighboring cells; MPS rounded both to 0.99998939, changing the selected maximum and location-refinement cell.

The runtime now computes positive sigmoid values using the mathematically identical complement `1 - sigmoid(-x)`. It preserves the distinction near 1.0 in float32. No weights were changed and the tolerance was not relaxed. The full video was rerun and passed with maximum error 0.0000725 pixels. A regression test specifically covers these two logits.

## Architecture/operator checks

- Every one of the 269 checkpoint tensors was mapped; missing/extra tensors cause conversion failure.
- Nine real sample frames were compared at dense heatmap/location-refinement level and decoded coordinates during development.
- Final public graph dense maps were compared against TensorFlow on random RGB inputs at 95×129, 96×130, 97×131, and 350×1920, on both CPU and MPS. Maximum absolute heatmap differences were below 6e-9 and location-refinement differences below 3e-6. These synthetic inputs check shape/padding semantics, not animal-tracking accuracy.
- Six automated regression tests pass: TF transpose-SAME alignment, stride/dilation and odd/even shapes, original x/y offset decoding, stable positive sigmoid, no implicit CPU fallback, and comparator rejection of drift/misaligned frames.

```bash
python -m unittest discover -s RotatingBeam/DLC-Network/legacy_gpu/tests -v
```

## CUDA status

The code has an explicit CUDA path and IEEE FP32 settings for both older and newer PyTorch precision APIs. The user's planned RTX 6000 Ada / Ubuntu 24.04.5 / PyTorch 2.11.0 CUDA 13.0 target has not been accessed or benchmarked. Its independent DLC 3.0.0rc14 Cylinder Test environment was not modified. Run the same numerical comparison on the server before starting production batches. CUDA performance is not inferred from MPS results.

The converted `.pt` artifact contains the original checkpoint SHA-256s and CC BY-NC 4.0 provenance. Runtime code and transformed weights have separate licenses; see [NOTICE.md](NOTICE.md).

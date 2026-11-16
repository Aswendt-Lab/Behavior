# Rotating Beam example videos and verification

[Network selection](../README.md) · [Current GPU model](../RotatingBeam3.1-GPU/README.md) · [Verification results](verification/results.json)

Eight supplied recordings are included with raw videos, historical TensorFlow predictions and current **shuffle 9 / 150000** GPU predictions. They cover **3453 frames / 65607 landmark-frame observations**. Files were copied without re-encoding; [manifest.json](manifest.json) records original names, source locations relative to the supplied example directory, sizes, SHA-256 hashes, model identity, confidence cutoffs and numerical comparison statistics.

## Watch and compare

Open the MP4 links below on GitHub or download them for a local player. Each recording folder contains `raw.mp4`, `historical.h5`, `shuffle9.h5`, `shuffle9.csv` and `shuffle9_labeled.mp4`. A supplied historical labeled video is also included where available. Prediction coordinates refer to the raw video's dimensions.

| Recording | Frames | Historical shuffle / iterations | Raw video | Current shuffle 9 | Historical overlay | Median / p95 disagreement at 0.9 |
| --- | ---: | --- | --- | --- | --- | --- |
| PB1 | 312 | 7 / 175000 | [watch](PB1/raw.mp4) | [watch](PB1/shuffle9_labeled.mp4) | [watch](PB1/historical_labeled.mp4) | 1.918 / 6.248 px |
| PB2 | 387 | 7 / 175000 | [watch](PB2/raw.mp4) | [watch](PB2/shuffle9_labeled.mp4) | Not supplied | 2.035 / 6.025 px |
| PB-Trial1 | 387 | 8 / 200000 | [watch](PB-Trial1/raw.mp4) | [watch](PB-Trial1/shuffle9_labeled.mp4) | [watch](PB-Trial1/historical_labeled.mp4) | 2.202 / 8.988 px |
| SP | 373 | 9 / 150000 | [watch](SP/raw.mp4) | [watch](SP/shuffle9_labeled.mp4) | [watch](SP/historical_labeled.mp4) | 0.143 / 0.656 px |
| SR-P7 | 511 | 8 / 200000 | [watch](SR-P7/raw.mp4) | [watch](SR-P7/shuffle9_labeled.mp4) | [watch](SR-P7/historical_labeled.mp4) | 3.189 / 8.637 px |
| PB-P28 | 743 | 7 / 175000 | [watch](PB-P28/raw.mp4) | [watch](PB-P28/shuffle9_labeled.mp4) | [watch](PB-P28/historical_labeled.mp4) | 1.854 / 5.684 px |
| PB-Trial2 | 342 | 8 / 200000 | [watch](PB-Trial2/raw.mp4) | [watch](PB-Trial2/shuffle9_labeled.mp4) | [watch](PB-Trial2/historical_labeled.mp4) | 1.804 / 5.927 px |
| PB-P56 | 398 | 7 / 175000 | [watch](PB-P56/raw.mp4) | [watch](PB-P56/shuffle9_labeled.mp4) | Not supplied | 2.231 / 5.874 px |

PB1, PB2, PB-Trial1, SP and SR-P7 are the five user-tested DLC runs (**1970 frames**). Their temporary project/scorer name was `RotatingBeamSPGPU`; they use the same converted shuffle-9 tensors as the distributed `RotatingBeamGPU` project. PB-P28, PB-Trial2 and PB-P56 are three additional standalone MPS runs (**1483 frames**), exported with the original shuffle-9 scorer. Scorer names differ; landmark names/order and the learned weights are preserved. The exact released model hash is recorded in the manifest and [model provenance](../RotatingBeam3.1-GPU/SOURCES.json).

The first five current overlays use a **0.95 display cutoff**; the three additional overlays use **0.6**. Historical display settings are not established for all supplied overlays. Label visibility therefore cannot be compared directly between videos. All current CSV/HDF5 files retain all predictions. Use **0.6 for inspection** and the established **0.9 analysis cutoff**, reviewing missing-data quality. The SR-P7 current overlay is 1856 pixels wide versus the raw video's 1858; this rendering discrepancy does not change exported full-width coordinates. The supplied PB1 historical overlay plays at 28.34 fps versus 28.314729 fps for its raw/current video, with the same 312 frames; compare by frame index, and use raw FPS for timing.

The `videos_newnetworkARM` directory supplied the matching raw recordings, but its older shuffle-7 GPU results are superseded and are not presented as the current model. Temporary extracted PNG frames, duplicate raw copies, pickle exports and historical prediction-only files without a supplied matching raw video are omitted. The historical SP CSV was previously modified; the authoritative supplied HDF5 is used instead.

## What was verified

Every included raw/annotated video is fully decoded. Every frame and named landmark in the historical/current HDF5 pair is checked for alignment and finite values, with valid likelihoods. Current CSV values match HDF5 at stored precision. Historical disagreement statistics are recomputed at 0.6, 0.9 and 0.95. They measure **differences between trained variants**, not anatomical error or conversion fidelity. Even the older SP result with the same shuffle/iteration label differs from the recovered final checkpoint; repeated training runs reused that name, so checkpoint hashes identify the selected weights.

Numerical conversion fidelity is checked separately against frozen exports from the **same recovered shuffle-9 TensorFlow checkpoint**:

- **SP: all 373 frames** pass; maximum all-point coordinate difference is **0.000068151 pixels**, maximum likelihood difference **0.000002683**.
- **PB1, PB2, PB-Trial1 and SR-P7: 68 selected frames** pass, covering uniform samples and large historical disagreements. Maximum all-point coordinate difference is **0.000083676 pixels**. These are selected-frame tests, not full TensorFlow reruns of those four videos.
- The three additional recordings have historical comparisons but no fresh TensorFlow parity run. They must not be counted as additional matched-checkpoint conversion tests.
- The released native DLC project separately passed full **387-frame PB2** analysis with values exactly equal to the user-run shuffle-9 predictions, plus GUI loading and labeled-video generation. The runtime's **14 regression tests passed**. See the [model validation record](../RotatingBeam3.1-GPU/runtime/VALIDATION.md).

Frozen TensorFlow references and original frame-index lists are included in `verification/tensorflow/` and the manifest, enabling a portable recheck against the shipped full GPU tables. The default numerical gates are **0.1 pixels** for jointly confident predictions (likelihood ≥0.9 in both outputs) and **0.0001 likelihood difference** across all predictions; all-point coordinate differences are reported as well.

## Reproduce the checks

Using the documented ARM/NVIDIA runtime environment, or the existing `DEEPLABCUT` environment, run from the repository root:

```bash
python RotatingBeam/DLC-Network/examples/verify_examples.py   --report local-projects/example-verification.json
```

This needs NumPy, pandas, PyTables and OpenCV, with no GPU, DLC or TensorFlow runtime. It verifies file hashes, video decoding, table consistency, the historical summary statistics and matched-checkpoint parity against archived TensorFlow outputs. It **does not run new model inference**. [verification/results.json](verification/results.json) is the checked result for the distributed files.

To test inference on a new machine, choose a new output directory and run the current model on a raw example:

```bash
python RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/infer.py   --config RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/inference.yaml   --video RotatingBeam/DLC-Network/examples/SP/raw.mp4   --output local-projects/example-SP-rerun --device mps
```

For NVIDIA use `--device cuda`. Compare the resulting HDF5 to `verification/tensorflow/SP.h5` using the [comparison command](../RotatingBeam3.1-GPU/README.md#quality-and-video-by-video-verification). The script accepts different scorer names with identical frame and landmark order.

## Interpretation and limits

Worst-frame review supports the broader-view shuffle-9 default: several historical reflection/background/orientation errors are corrected. Some paw confidence and coverage decrease. SP right-beam median likelihoods remain approximately 0.67–0.68; only 31/373 observations per right-beam landmark exceed 0.9. These examples do not provide manually annotated anatomical or behavioral ground truth. Downstream kinematics/classifier accuracy still requires validation; draft traversal results are consistency checks only. **Apple MPS is tested; NVIDIA CUDA, Windows and the newer server DLC release still require target validation.**

The following original audit artifacts cover the five user-tested recordings, not all eight: [per-landmark differences](verification/historical-vs9-per-landmark.csv), [confidence coverage](verification/landmark-confidence-coverage.csv), [worst disagreements](verification/worst-disagreements.csv), and [draft traversal sanity checks](verification/traversal-sanity-checks.csv). Recording names there match `original_video_name` in the manifest. Frame indices are zero-based. The confidence/traversal tables also retain the previous shuffle-7 GPU comparison, explicitly labeled `shuffle7`.

![Inspected disagreements: yellow historical prediction, cyan shuffle 9](verification/video-by-video-disagreements.png)

## Sources and rights

Recordings and historical outputs were supplied by the repository maintainer in the `example` directory; the manifest preserves their original filenames. Current outputs are the supplied MPS DLC runs and the documented additional MPS verification runs. Original project/model attribution: Kloubert S, Aswendt M, Wieters F (2020), *Automated movement analysis of mouse beam walking using neural networks*, [G-Node DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/). The selected follow-up shuffle-9 weights came from the November 2022 deNBI backup, rather than the original selected 2020 checkpoint.

Existing source-material and model rights remain unchanged; the repository's Apache-2.0 license does not relicense third-party recordings or network weights. See the [model notices](../RotatingBeam3.1-GPU/runtime/NOTICE.md). The new verification script follows the repository's Apache-2.0 license and calls the existing LGPL comparison utility.

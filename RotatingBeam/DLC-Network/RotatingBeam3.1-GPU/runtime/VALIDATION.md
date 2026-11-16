# Numerical and speed validation

**Current distributed default: recovered deNBI shuffle 9 / 150000.** The final adoption section below records the current project. Earlier source-7 and local-test sections are historical development evidence, not the current checkpoint identity.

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
- Eight automated regression tests pass, including runner configuration path resolution/CLI overrides and invalid-configuration rejection, plus: TF transpose-SAME alignment, stride/dilation and odd/even shapes, original x/y offset decoding, stable positive sigmoid, no implicit CPU fallback, and comparator rejection of drift/misaligned frames.

```bash
python -m unittest discover -s RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/tests -v
```

## Configuration and folder reorganization check (16 November 2026)

After moving the runtime inside `RotatingBeam3.1-GPU` and adding standalone settings (now named `inference.yaml`), the public `--config` command was rerun on the identical full 312-frame reference video with MPS, batch size 8, and labeled-video generation. It passed the unchanged numerical gate: maximum all-point coordinate difference 0.000072431 pixels; maximum likelihood difference 0.0000022054. This repeat took 25.85 seconds (12.07 fps); timing varies between runs. Both original and adapted weight files retained their verified hashes. Results are under ignored `local-projects/reorganized-gpu-config-validation`.

The two additional automated checks cover configuration-relative weight paths, command-line overrides, and rejection of invalid settings or a DLC GUI project configuration. Those eight runner tests pass. `inference.yaml` is the standalone settings file; `config.yaml` now belongs to the native DLC project described below.

## Native DLC project and GUI integration (16 November 2026)

The adapted project identity is `RotatingBeamGPU`, scorer `Behavior`, date `Nov16`, engine `pytorch`, shuffle 7. Original task/author/date/checkpoint provenance remains explicit in `source_model` and the packaged snapshot metadata. `snapshot-000.pt` is a DLC packaging index; no additional training occurred. Packaging only prefixes state-dictionary keys with `backbone.network.`; every stored tensor was checked bit-identical to the previously validated artifact.

The actual DLC 3.0.0rc6 GUI was instantiated offscreen through the included launcher path. It loaded this project's configuration, PyTorch engine, shuffle 7, and 11 tabs, then closed successfully. The launcher registers custom components through DLC's public registries before model construction and resolves an explicit device; it does not modify installed DLC source. Without the optional environment hook, a stock `python -m deeplabcut` session does not perform this custom registration. The standard-startup fix below adds it.

Native `deeplabcut.analyze_videos` completed the identical full 312-frame recording with MPS and batch size 8. The unchanged comparison gate passed: maximum all-point coordinate error **0.000072431 pixels**, maximum confidence error **0.0000022054**, 3852 jointly confident pairs. Results and parity report are under ignored `local-projects/dlc-gui-adaptation-2026-11-16`. This validates DLC preprocessing, native snapshot loading, registered graph/predictor, and CSV/HDF5 output together. Native `deeplabcut.create_labeled_video` also generated all 312 labeled frames successfully at cutoff 0.6; this DLC version required an absolute `destfolder` path for that call. It does not establish Windows/CUDA support or compatibility with a different DLC release.

A ninth regression test loads the packaged snapshot through DLC's own inference runner on CPU and compares predictions to the faithful raw-RGB graph on odd/even image sizes. It catches normalization or coordinate transformations introduced by the DLC integration. The model configuration disables ImageNet normalization, resizing, and automatic padding. The existing eight layout/precision/config/comparator tests are retained; all nine tests pass. The optional standalone runner also completed its 16-frame MPS smoke clip using the same packaged native snapshot and `inference.yaml`.

## Standard DLC startup regression fix

The user subsequently reproduced an unregistered-backbone error in a session started normally with `python -m deeplabcut`. The project now provides `install_dlc_adapter.py`, which installs one `.pth` hook in the selected environment. The hook remains lazy until DLC imports, then registers the graph; it does not patch DLC source. The installer also validates nonempty task/scorer/date fields and resolves the device and project paths. The current project config has valid `RotatingBeamGPU`, `Behavior`, and `Nov16` values.

Installed and tested in the current `DEEPLABCUT` environment. A fresh process without manual adapter imports successfully exercised the normal GUI Open Project action, selected shuffle 7, and completed all 312 reference frames through native DLC analysis on MPS. The unchanged gate passed again: maximum coordinate difference **0.000072431 pixels**, maximum confidence difference **0.0000022054**. Results are under ignored `local-projects/dlc-gui-adaptation-2026-11-16/standard-startup-results`, with `standard-startup-parity.json` beside that folder.

Two additional regressions check lazy registration in a fresh Python process and rejection of an empty project date before DLC path construction. **All 11 tests pass.** Restarting an already-running DLC session is necessary to activate the newly installed environment hook. On another machine/environment, install the hook there separately; relocating the checkout requires reinstalling it.

## User-run three-recording verification (16 November 2026)

Compared the supplied user outputs for PB1 (312 frames), PB2 (387 frames), and SP (373 frames): **1072 frames / 20368 landmark-frame predictions**. All source videos in the historical and new output folders were byte-identical. All 14 raw/labeled MP4 files fully decoded; all new CSV, HDF5, and full-prediction pickle values agreed at their stored precision. Original PB3/PB4 outputs had no corresponding new videos/results and were not included in matched-model testing.

Matched TensorFlow CPU inference with the same original shuffle-7 / 175000 checkpoint passed the unchanged HDF5 and CSV gates for **all three supplied GPU outputs**. PB1 reused the frozen same-video baseline; fresh CPU baselines were run for PB2 and SP. Maximum all-point HDF5 coordinate differences: PB1 **0.000072431 px**, PB2 **0.000070382 px**, SP **0.000068238 px**. Maximum likelihood difference across the three was **0.000002563**. The source checkpoint hashes matched the adapted snapshot provenance.

Historical PB1/PB2 results were close in median (0.298 / 0.293 pixels at jointly accepted likelihood ≥0.9), but not bit-identically reproduced. PB2 had three jointly confident disagreements above 50 pixels (frames 73, 76, 78); inspected historical points were on the mirror image while the adapted/current TensorFlow points were on the main mouse. The historical runtime/input/checkpoint details cannot all be reconstructed from output files alone.

**SP is a different historical checkpoint and has a tracking failure with this source model.** Its historical metadata specifies shuffle **9 / 150000**, not the converted shuffle 7 / 175000 model. In the GPU output, the snout lies in the fixed apparatus ROI x=590–615, y=190–215 with likelihood ≥0.9 in **300/373 frames**; inspected examples show the point on apparatus while the mouse is elsewhere. ROI likelihoods are 0.995208–0.998407. This is reproduced by the matching TensorFlow baseline and is therefore not a conversion regression. Neither a 0.9 nor a 0.95 cutoff removes it. The ROI count is an automated flag, not a manually labeled accuracy estimate. Do not use this SP output for unreviewed kinematics; matching the historical SP model would require its separate shuffle-9 / 150000 checkpoint.

The primary historical SP CSV also differs from its HDF5 in all 373 `forepaw_left/y` cells (maximum 175.174 pixels). Its backup CSV agrees with HDF5. HDF5 was used as the raw prediction reference. This file discrepancy is distinct from both the checkpoint difference and the background false detection.

Full reports, per-landmark/frame CSVs, matched comparison JSON, input hashes, and inspected-frame plots are retained locally under ignored `local-projects/verification-user-videos-2026-11-16/REPORT.md` and `verification.json`. No manually labeled ground truth was supplied, so conversion fidelity does not establish anatomical accuracy or downstream event/stride accuracy.

## Alternative archive and expanded recordings (16 November 2026)

The user confirmed that the earlier inspected PB examples are better with the GPU outputs and that the SP examples are incorrect. This records qualitative review, not a complete manually labeled accuracy evaluation.

The expanded archive contains 57 checkpoint data/index pairs across shuffles 1–8. Its shuffle-7 / 175000 weights match this project's source exactly. Shuffle-8 / 200000 weights are present and differ in 163 of 269 tensors; saved dataset documentation records 1120 train / 59 test frames for shuffle 7 and 1081 / 57 for shuffle 8. The two are distinct trained variants, not just hardware-specific copies. Both saved graphs identify TensorFlow 1.13.1. deNBI output metadata confirms November 2022 use of shuffle 7 / 175000 and shuffle 9 / 150000 beneath `/vol/storage/owncloud/VM_denbi/`; the supplied deNBI copy has predictions but no checkpoint directory. No shuffle-9 weights or definitive Tesla hardware identifier were found in the supplied archive. GPU-installation paths do not establish the exact accelerator model.

All eight supplied GPU/historical pairs were compared over **3453 frames / 65607 landmark-frame observations**. All current raw-video pairs are byte-identical. All eight new CSV and full-prediction pickle outputs agree with their HDF5 at stored precision; all 34 raw/labeled videos fully decode. The SR P7 new labeled video is 1856 pixels wide versus a raw width of 1858; coordinate comparisons use full raw dimensions. The previously noted SP historical CSV discrepancy remains.

The five additional recordings include two historical shuffle-7 runs and three historical shuffle-8 runs. Existing full-video TensorFlow parity checks still cover the original three videos. For the five additional videos, **113 selected frames** (uniform coverage plus worst confident historical disagreements) were preserved losslessly and compared to the original shuffle-7 TensorFlow model. All selected checks passed, with maximum all-point error **0.000074085 pixels**. These are selected-frame cross-checks, not full-video TensorFlow reruns of those five recordings; historical/new table comparisons cover every frame.

A **local-only** shuffle-8 GPU conversion mapped all 269 tensors without training. It was run on the three historical shuffle-8 recordings and SP. Its **67 selected-frame** checks against its own TensorFlow checkpoint passed, maximum all-point error **0.000071012 pixels**. Historical shuffle-8 median disagreement improved from about 1.86–2.35 pixels with the current shuffle-7 model to 0.10–0.16 pixels with recovered shuffle 8. This demonstrates matching historical variant identity, not superior anatomical accuracy. The current distributed DLC project remains shuffle 7; the local variant has not replaced it.

Shuffle 8 still produces apparatus-region snout detections in SP (203/373 frames accepted at 0.9), so it is not an approved replacement for missing shuffle 9. The original shuffle-9 data/index weights and matching pose settings are needed to preserve that historical model. Full lineage, frame/landmark statistics, sampled TensorFlow checks, and review plots are retained under ignored `local-projects/network-lineage-2026-11-16/REPORT.md` and `consolidated-verification.json`.

## Completed archive: shuffle 9 recovered (16 November 2026)

The user subsequently confirmed file copying was complete. Earlier missing-shuffle-9 findings above were provisional: the completed deNBI copy contains **shuffle 9 / 150000**, both checkpoint data/index files, pose settings, training metadata, and training logs. There are 187 checkpoint pairs across the three supplied copies (57 root, 57 MacPro, 73 deNBI). Selected shuffle-7 / 175000 and shuffle-8 / 200000 checkpoint hashes agree across all copies.

The recovered shuffle-9 graph identifies **TensorFlow 2.9.1**. Its log records two optimization runs to 150000 iterations on 26–27 November 2022, initialized from the ImageNet ResNet checkpoint. It differs from shuffle 7 and 8 in 163 of 269 tensors. Stored dataset documentation records 1104 train / 59 test frames, including 20 additional SP training images. It is a retrained variant, not solely a hardware/runtime copy. GPU-environment paths support deNBI use; the exact Tesla model remains undocumented in these files. Two runs reached the same checkpoint filename; differing older/later historical outputs with that label are consistent with checkpoint replacement, but the earlier weight version is not separately available to compare.

A **local-only shuffle-9 GPU adaptation** maps all 269 source tensors without new training. It completed all 373 frames of the problematic SP example and all 695 frames of an archived deNBI clip. Full matched TensorFlow CPU/MPS comparison on the 373-frame SP example passed unchanged gates: maximum all-point coordinate difference **0.000068151 pixels**, maximum likelihood difference **0.000002683**. Median disagreements with historical results were 0.143 pixels for the user SP example and 0.165 pixels for the later archived `_v9` output. The earlier same-name historical output differs more, median 2.253 pixels.

The recovered model removes the inspected SP snout/apparatus error: **0/373** confident snout predictions in the flagged ROI, versus 300/373 with shuffle 7 and 203/373 with shuffle 8. This does not establish zero anatomical errors. Right-beam landmark median confidences remain about 0.672 / 0.683, with only 31/373 frames accepted at 0.9; some body landmarks also have low confidence. The archived deNBI clip contains training images and is not an independent accuracy holdout.

A separate DLC-loadable review project, `RotatingBeamSPGPU`, was prepared under ignored `local-projects/network-lineage-complete-2026-11-16/RotatingBeamSPGPU-DLC/config.yaml`. It uses shuffle **9**, PyTorch, and explicit MPS. Normal GUI project loading and native inference on four inspected frames passed; packaged tensor values are bit-identical to the standalone conversion. The distributed/current shuffle-7 project has not been replaced. The complete report, labeled videos, before/after figure, and JSON evidence are under `local-projects/network-lineage-complete-2026-11-16/REPORT.md`.

## Shuffle-9 default adoption after user video review (16 November 2026)

The user visually approved five native DLC shuffle-9 runs and requested adoption if video-by-video verification supported it. Compared all **1970 frames / 37430 landmark-frame predictions** against their historical outputs, plus ran shuffle 9 on the other three available recordings (eight pairs / 3453 frames in total). The decision is to use shuffle 9 as the broader-view `RotatingBeamGPU` default, preserving the original Intel TensorFlow shuffle 7 separately. This is not a claim of improved accuracy for every joint or a new training run.

| User video | Historical trained variant | Jointly confident median / p95 disagreement | Inspected result |
| --- | --- | --- | --- |
| PB1 | shuffle 7 / 175000 | 1.918 / 6.248 px | On-mouse assignments; some hindpaw uncertainty remains. |
| PB2 | shuffle 7 / 175000 | 2.035 / 6.025 px | Corrects historical mirror assignments at entry/exit; the largest difference is after the sanity-check traversal endpoint. |
| PB BL Trial1 | shuffle 8 / 200000 | 2.202 / 8.988 px | Inspected foot/ankle exit assignments track visible limbs; lower confidence in some paws. |
| SP | shuffle 9 / 150000 | 0.143 / 0.656 px | Recovers the mouse snout instead of the fixed apparatus; beam/body confidence limitations remain. |
| SR P7 | shuffle 8 / 200000 | 3.189 / 8.637 px | Inspected turn correctly changes head/back orientation; left-paw coverage decreases. |

All five source videos match the historical raw files. CSV and full-prediction pickle data agree with HDF5 at stored precision; all ten raw/p95-labeled videos fully decode. The SR p95 rendering remains two pixels narrower than raw input (1856 vs 1858); coordinate comparisons use the full raw geometry. Numerical reproduction is not assessed by comparing different trained historical variants.

Full original shuffle-9 TensorFlow/MPS comparison on the user's **373-frame SP output** passes (max all-point error **0.000068151 px**, max likelihood error **0.000002683**). Across the other four user videos, **68 selected frames** cover uniform samples and the largest historical disagreements; all pass unchanged gates, max all-point error **0.000083676 px**. Those are selected-frame checks, not full-video TensorFlow reruns of the four recordings.

The promoted main project's native package contains exactly the recovered converted tensor values, with source-checkpoint hashes in `SOURCES.json`. Its actual DLC GUI launcher loads the declared default **9**. Full native MPS analysis of **all 387 PB2 frames** is exactly equal to the user's tested `RotatingBeamSPGPU` output at stored float32 values; native labeled-video creation succeeds. Normal-startup lazy registration remains supported. **All 14 regression tests pass**, including declared-shuffle routing, rejection of renamed old-checkpoint provenance, native DLC preprocessing, and a mocked check that CUDA precision is set inside the analysis process itself. This mocked check does not constitute CUDA hardware validation.

The unchanged draft kinematics sanity check, using actual video FPS and 0.9 cutoffs, gives historical versus shuffle-9 traversal start/end frames: PB1 100–246 vs 101–246; PB2 74–309 vs 76–309; Trial1 93–254 vs 92–253; SP 50–372 vs 50–372; SR 125–510 vs 129–510. Static calibration succeeds in all five. These are consistency checks, not manual behavioral validation; the SP routine reaches video end in both cases and does not establish correct fall timing.

Quality trade-offs are explicit. Within the draft PB1/PB2 traversal windows, right-hindpaw confidence coverage decreases from about 94.6%/94.5% historically to 80.8%/81.2%, while right-forepaw coverage improves from 62.6%/70.8% to 82.2%/90.2%. Some whole-clip left-paw coverage drops more. SP right-beam points exceed 0.9 in only 31/373 frames, despite resolving the background snout error. Keep missing-data and calibration quality checks; do not lower thresholds or assume legacy downstream classifier/kinematic validation transfers unchanged. No manually labeled anatomical ground truth was supplied.

The sole active GPU model folder is now `RotatingBeamGPUNov16-trainset95shuffle9`, with native `snapshot-000` denoting packaging of the 150000-iteration source. The previous source-7 GPU package/config was preserved under ignored `local-projects/shuffle9-adoption-2026-11-16/previous-default-shuffle7`. The original Intel source-7 checkpoint is retained in the original project. Current Readmes, normal-DLC setup, direct launcher, standalone settings, provenance, and hashes identify shuffle 9. Evidence is in `local-projects/shuffle9-adoption-2026-11-16/REPORT.md` and `adoption-verification.json`. No commit/push has been performed for this adoption.

## CUDA status

The code has an explicit CUDA path and IEEE FP32 settings for both older and newer PyTorch precision APIs. The user's planned RTX 6000 Ada / Ubuntu 24.04.5 / PyTorch 2.11.0 CUDA 13.0 target has not been accessed or benchmarked. Its independent DLC 3.0.0rc14 Cylinder Test environment was not modified. Run the same numerical comparison on the server before starting production batches. CUDA performance is not inferred from MPS results.

The converted `.pt` artifact contains the original checkpoint SHA-256s and CC BY-NC 4.0 provenance. Runtime code and transformed weights have separate licenses; see [NOTICE.md](NOTICE.md).

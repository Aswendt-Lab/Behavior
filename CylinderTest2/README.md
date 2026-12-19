# CylinderTest2 — Mouse forepaw tracking and behavioral analysis

[Repository overview](../README.md) · [Original CylinderTest workflow](../CylinderTest/README.md)

**Aswendt Lab | Status: 19 December 2026.** Pose model selection completed; independent behavioral validation pending.

CylinderTest2 builds on the original [DeepLabCut (DLC) snapshot 6200](../CylinderTest/DLC-Network/Subset9/README.md) and [Random Forest V4 detector](../CylinderTest/Kinematics/RF-ContactDetection/README.md). The project evaluates alternative pose models for future detection of first wall contact, left, right and simultaneous bilateral contacts, and paw dragging.

## Thesis comparison

[Validation report (PDF)](docs/reports/CylinderTest2_Handover_Manual_Validation.pdf) · [Methods and results](docs/thesis_validation.md) · [Rater instructions](experiments/ThesisValidation_M2a/README.md)

The historical DLC6200 analyses reproduced on 240 images and 58 recordings. **M2a displayed 427/480 forepaw positions**, versus 321/480 for DLC6200. Two new human assessments are needed to measure accuracy. The historical contact detector matched 794/865 markers. New paired-camera scores remain unavailable because acquisition timing could not be verified. No independent subset has been established.

## Available files

The [M2a model directory](experiments/CP09_MouseIdentity/models/M2a_MouseViT_768/README.md) contains the configuration template, training status and checkpoint identification. The [results](docs/results/README.md) include aggregate exports from the lab archive. The [CP15 validation set](validation/README.md) includes the images, manual annotations and saved predictions needed to reproduce the final comparison. Model weights, training images and later annotation edits remain in the private archive.

**Selected pose model: M2a (MightyMouse/MouseViT 768, 17 landmarks).** This is a practical development decision based on shared validation images and two visual reviews, not independently established behavioral superiority.

![Pose experiments from the DLC baseline through Lightning Pose and MouseViT to the selection of M2a](docs/figures/01_experiment_overview.png)

## Checking the results

Run the [validation script](tools/verify_cp15.py) from `CylinderTest2/` with Python 3.9 or later. It uses only the standard library.

```bash
python3 tools/verify_cp15.py
```

The script verifies the SHA-256 checksums of the [147 unmarked PNGs](validation/images/), matches each image to its [manual annotations](validation/annotations.csv) and [four prediction tables](validation/predictions/), and recomputes the [per-paw results](docs/results/final_pose_metrics_pcutoff05.csv). It also checks the pooled results in this README.

The [validation guide](validation/README.md) describes the CSV format and image IDs. These images were used for model selection. The results describe performance on this development split and do not establish accuracy on new animals.

The script uses saved predictions. Running the networks again requires the trained checkpoints and a compatible Lightning Pose environment. For visual review, see the [two comparison videos and five example frames](#video-examples).

## Experiment history

| Experiment | Approach | Outcome |
|---|---|---|
| A0 | DLC iteration 16, snapshot 6200, 17 landmarks | Reference; low confidence and identity errors |
| SuperAnimal | Generic animal pretrained models and bodypart/frame mapping | Exploratory; preserve actual findings, no demonstrated improvement |
| A1 | Fine-tuning from original snapshot 6200, best epoch 4 | No overall improvement; catastrophic L outlier; same five suspected swaps |
| A2 | Animal ROI from A0 non-forepaw points; crop inference mapped back | Improved some predictions and right-paw error, but left outliers increased |
| C1a–e | Lightning Pose supervised; ResNet50 versus AP10K; standard/high/native resolution; intensive runs | C1c/C1e promising visually, but outliers and switches persist |
| CP09 / M2a and M2b | Mouse-specific ViT at 768 and 1024 resolution; 17 landmarks | Visual improvement over C models |
| CP10 / T3a | Temporal identity study, original-frame mapping and context extraction | T3a did not eliminate L/R errors; context QC required |
| CP11 / M3a, M2a-S | Fixed context-based temporal and matched single-frame subset control | No clear advantage over M2a |
| CP12 / M4a | Anatomical left/right swap pilot | At threshold 0.5, 14 of 16 proposed swaps increased error |
| CP13 / M4b, M4d, M4c | 40,000-step supervised comparison: 2, 9 and 17 landmarks | All finished; modest localization gains, no consistent visual improvement |
| CP14 | Local annotation-review GUI; 130 images marked reviewed | Legacy annotation errors found; wrist/digit labeling deferred; no retraining on exports |
| CP15 | Same 147 validation images plus MN and PB24 continuous clips | M2a selected for CP16 |
| CP16 | Paired tracking, matched RF refits and manual review | Seven development animals, 22,856 reviewed frames. [Frame results](docs/thesis_validation.md#cp15-through-cp18a) |
| CP17 | Exploratory identity refinement | Geometry rejected for all seven pairs. Zero corrections applied. |
| CP18A | Proposed single-camera rearing cycles | First contact and first drag are separate. Pending. |

See [experiment details and provenance](docs/EXPERIMENT_HISTORY.md).

## Quantitative results

### Original DLC and variants

Historical iteration-16 test set: 164 images (153 L and 155 R annotated paws). Metrics include all valid in-bounds predictions without a likelihood filter. These are **not directly comparable** to the 147-image CP15 development split.

| Model | Left RMSE (px) | Right RMSE (px) | Left median (px) | Right median (px) | Suspected paired swaps |
|---|---:|---:|---:|---:|---:|
| A0 original | 28.15 | 29.32 | 2.70 | 2.51 | 5/151 |
| A1 fine-tuned | 56.30 | 29.71 | 2.75 | 2.68 | 5/151 |
| A2 ROI | 53.96 | 26.68 | 2.54 | 2.22 | 6/151 |

A1 had a 580-pixel low-confidence left-paw outlier. A2 included 152/153 L and 155/155 R annotated paws in its crops. Suspected swaps were identified heuristically (both predictions closer to opposite manual labels and within 15 px); some manual labels can themselves be wrong.

### Final model comparison (CP15)

Shared validation partition: 147 images, 272 annotated paw positions (137 L, 135 R). Accept likelihood ≥0.5. Pooled RMSE weights squared errors by accepted counts. Correct-within-25 and coverage use all annotated positions; missed predictions do not count as correct.

| Model | Landmarks | Pooled RMSE (px) | Coverage | Within 25 px | >50 px errors | Missed |
|---|---:|---:|---:|---:|---:|---:|
| **M2a** | 17 | 18.59 | 98.53% | 93.01% | 12 | 4 |
| M4b | 2 | 16.67 | 98.90% | 94.12% | 11 | 3 |
| M4d | 9 | 17.53 | 99.63% | 94.12% | 11 | 1 |
| M4c | 17 | 18.83 | 99.63% | 93.75% | 13 | 1 |

The [verification script](tools/verify_cp15.py) reproduced both paw rows for all four models from saved predictions and annotations.

![CP15 comparison of left and right paw errors, accuracy within 25 pixels and detection coverage](docs/figures/02_final_pose_metrics.png)

M4b/M4d achieved modest localization gains, but the reviewed videos revealed failures during wall contact; M2a preserves nine animal and eight cylinder landmarks for the RF interface. High confidence does not guarantee correctness. Validation images were used repeatedly for development; this is not an independent animal-level behavioral test. Legacy manual ground truth contains observed L/R errors. GUI corrections were not applied to these metric tables.

## Video examples

The four panels show the models on the same camera 2 footage. Blue **L** marks the anatomical left forepaw and red **R** marks the right. The overlay hides predictions below 0.5 likelihood. A missing marker can mean low confidence even when the paw is visible.

| Download comparison | Duration | Frames | Review finding |
|---|---:|---:|---|
| [MN · MP4, 31 MB](docs/examples/MN_four_models_pcutoff05.mp4) | 30 s | 900 | All four models show identity or tracking errors. |
| [PB24 · MP4, 62 MB](docs/examples/PB24_four_models_pcutoff05.mp4) | 60 s | 1,800 | M2a tracked both paws correctly in some cases where the other models struggled. |

Both videos run at 30 fps. If GitHub does not preview the video, select **Download raw file**. The [example index](docs/examples/README.md) links to the full-resolution stills. Frame numbers start at zero.

![Illustrated tracking errors including swapped paw identities, duplicate labels on one paw and intermittent loss](docs/figures/03_tracking_failure_modes.png)

### MN comparison

**Frame 170 · 5.67 s.** The mouse lifts its left paw behind its body while the right paw stays on the floor. All four models make an anatomical assignment error.

![MN frame 170 showing an obscured left paw across all four models](docs/examples/MN_frame_0170.png)

**Frame 213 · 7.10 s.** All four models lose the right paw’s position on the wall despite high confidence scores.

![MN frame 213 comparing right paw locations during wall contact](docs/examples/MN_frame_0213.png)

**Frame 437 · 14.57 s.** M4d places both labels on the same paw.

![MN frame 437 showing duplicate paw localization in M4d](docs/examples/MN_frame_0437.png)

### PB24 comparison

**Frame 62 · 2.07 s.** The reviewer judged M2a to be the only model that located both paws correctly.

![PB24 frame 62 comparing the positions of both paws](docs/examples/PB24_frame_0062.png)

**Frame 1009 · 33.63 s.** All four models miss the left paw’s location. Several panels show overlapping markers. The left paw was detected in nearby frames.

![PB24 frame 1009 showing intermittent left paw tracking errors](docs/examples/PB24_frame_1009.png)

The reviewer also flagged right paw errors in M4d and M4c without specifying a frame. These selected examples illustrate failure modes. They cannot establish how often each error occurs.

## From pose to behavior

![Planned CP16 workflow from synchronized cameras through M2a tracking and cylinder calibration to contact validation](docs/figures/04_behavioral_roadmap.png)

A static cylinder should be calibrated separately per recording/view after checking camera stability. Temporal filtering must preserve real contact transitions and must not hallucinate missing positions. Both cameras require verified synchronization and distinct prediction filenames. Existing RF output “both” denotes participation by both paws over an aggregated episode, not necessarily simultaneous contact.

The recovered RF archive contains 23,157 reviewed frame-label rows across eight original recordings, including targeted hard examples from 1041. A separate Excel-derived inventory contains 1,633 markers across 105 recordings; 1,053 markers are marked finished across 72 recordings, including 104 dragging markers. These are timestamp/event annotations, not automatically precise onset/offset labels or verified negative examples.

## Reproduction and repository layout

- [Codex handoff / migration checklist](CODEX_HANDOFF.md)
- [Detailed experiment history](docs/EXPERIMENT_HISTORY.md)
- [CP16 implementation and validation plan](docs/CP16_PLAN.md)
- [Annotation GUI source and operation](tools/annotation_gui/README.md)
- [Original figure generation code](tools/draw_documentation_figures.py)
- [Release asset collector](tools/collect_release_assets.py)
- [CP16 seven-pair inference launcher](tools/cp16_inference.py)

The lab server is authoritative for original inputs and experiment artifacts. Do not commit raw datasets, unapproved recordings, credentials, full training caches or large checkpoints to ordinary Git. Preserve them in private local storage with checksum manifests. Experiment configs, reproducible scripts, concise logs, metrics and approved video examples belong in the tracked tree.

DLC 3.0.0rc13 and separate Lightning Pose / MightyMouse conda environments were used on an NVIDIA RTX 6000 Ada Linux workstation. Record the exact installed versions per experiment from saved configs/logs.

The [verification record](Process.md) distinguishes checks on archived files from historical observations. The pose-selection evidence supports moving on to behavioral development, but independent contact, first-touch and dragging performance remains open.

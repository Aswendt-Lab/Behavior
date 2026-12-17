# Experiment history and evidence ledger

Status: 2026-12-16. Paths are relative to the original CylinderTest2 root unless absolute. Check actual files, configurations and hashes before publishing.

## Original baseline and data

Original project: external Subset9 project (`DLC_ROOT`). Original snapshot: dlc-models-pytorch/iteration-16/CylinderBottomUpJan29-trainset90shuffle1/train/snapshot-6200.pt; retain PyTorch model configuration and split metadata. Historical shuffle-1 dataset 1,639 merged annotated images, 1,475 training/development and 164 holdout. Training-set-index mismatch was diagnosed; working inference used actual model config. MN clip: results/actual_video_inference/run_20261207_122009/[private MN clip], 1920×1080, 30 fps, 900 frames. Baseline directories include manual_6200_ofxH7Y and manual_6200_0x7jmG; audit final verified outputs rather than rely on earlier status reports. Baseline MN likelihood >0.5 coverage ~27.8% L / 22.2% R (not accuracy). Initial SuperAnimal TopViewMouse/Quadruped explorations and frame alignment: recover actual mapping notes and inference outputs; no supported independent improvement claim. Inspect existing Process/Progress docs and CP06 training inventory.

## A1 and A2

A1 directory experiments/A1_DLC6200_finetune, init_checkpoint/snapshot-6200.pt, selected checkpoint dlc-models-pytorch/iteration-16/CylinderBottomUpJan29-trainset90shuffle1/train/snapshot-best-004.pt. Evidence in CP07c_manual_evaluation. 164 historical holdout images; L153 and R155 annotated. Five suspected swaps in each, same frames 57,91,99,534,1306. A1 frame 358 L error 580.12 px (likelihood 0.0735); inspection showed L at top of cylinder. Five 900-frame videos rendered (full pose, paws only, side-by-side).

A2 experiments/A2_ROI_inference: A0 landmarks indices 0,1,2,3,6,7 with likelihood ≥0.3 to locate animal; at least three reliable points; crop minimum nominal 640×640 with margin 400, clamped; 2 fallback full images. A0 checkpoint used on crop with offsets restored. 164 crops; 307/308 annotated paws inside. Left RMSE 53.96, right 26.68; P95 110.71/57.00; 6 suspected swaps. Retain crop_manifest.csv, prediction and metrics CSVs, representative comparisons; derived crops reproducible.

## C1 supervised Lightning Pose

Directory experiments/C1_LightningPose_supervised. User requested intensive training. Common LP validation partition (147 images, 137/135 annotated paws). Terminal receipt, predictions unthresholded:

| Model | L RMSE | R RMSE | L median | R median | Best logged val_supervised_rmse* |
|---|---:|---:|---:|---:|---:|
| C1a_resnet50 | 51.06 | 54.72 | 2.74 | 3.07 | 7.93 |
| C1b_AP10K_600ep | 49.54 | 51.36 | 3.14 | 3.03 | 7.43 |
| C1c_AP10K_highres_600ep | 50.98 | 76.41 | 2.82 | 2.75 | 8.63 |
| C1d_resnet50_highres_600ep | 89.30 | 77.80 | 2.59 | 2.71 | 9.31 |
| C1e_AP10K_native_600ep | 67.55 | 57.19 | 2.59 | 3.12 | 9.45 |

*Logged training metric not necessarily in original-image pixels or forepaw-only. C1a logged 60 validation evaluations; C1b–e logged 120 each. C1c initially failed, restarted with FD limit 65,536 and exited successfully; C1b/C1c/C1d exit 0 confirmed and C1e artifacts/logs exist (verify final exit). C1c/C1e visually favored after adding explicit L/R. Five 900-frame labeled MN outputs verified via ffprobe. Exact architectures, resolutions, optimizer and augmentations must come from saved YAML configs.

## Mouse-specific and temporal studies

- CP09 experiments/CP09_MouseIdentity/models/M2a_MouseViT_768: mouse-specific 17-keypoint model; 1,328 training /147 validation in internal partition. Visual improvement over C models. The [saved M2a configuration](../experiments/CP09_MouseIdentity/models/M2a_MouseViT_768/README.md) identifies a DINOv3 ViT-B backbone initialized from MightyMouse. The 1024-pixel M2b comparison completed as well. See the [CP09 results](results/mouse_transfer_validation_metrics.csv).
- CP10 experiments/CP10_TemporalIdentity: direct matching 24/114 folders (258/1475 images); recursive resolved file search improved to 87/114, 1235/1475 candidates, 0 ambiguous and 240 unmatched. Broken original symlinks present. Nonexact pixel comparisons require QC; no claim exact original frames. Extracted 764 context samples (682 train, 82 validation), 125 excluded for partition overlap; max adjacent MAE median 0.915, max 6.588. Extraction log requested final continuity QC. Preserve verification and context manifests; not independent animal split. DINOv3/MHCRNN availability inspected; do not claim training solely because code was inspected. T3a visual comparison not promising; confirm exact configuration/artifact.
- CP11 experiments/CP11_MouseTemporal: M3a_Temporal_fixed finished Dec14 14:36:13 (start 09:56:06); M2a_S_fixed finished 15:41:24, both exit 0. M3a best epoch39 step27000. No consistent visual improvement over M2a. Preserve checkpoints, fixed partition scripts and exact configs.
- CP12 [M4a pilot](results/M4a_threshold_analysis.csv) proposed 16 swaps at 0.5. Two reduced error and 14 increased it. No swaps were proposed at thresholds of 0.8 or higher.
- [Static cylinder calibration](results/static_cylinder_calibration.csv) flagged three low-confidence landmarks. MN top-left/right/front insufficient confidence; several bottom landmarks jittered, PB24 bottom-front max ~17.7 px; fixed geometry plausible but must be verified per recording/view.

## CP13 final optimization

experiments/CP13_FinalOptimization. All three sequential 40k runs exit 0:
- M4b_ForepawSpecialist_40k (2 landmarks): Dec15 09:47:58–14:34:41; best epoch70 step23500.
- M4d_Animal9_40k (9 animal landmarks): 14:34:41–19:26:27.
- M4c_FullLandmarkControl_40k (17 landmarks): 19:26:27–Dec16 00:20:24.
- Total wall time 14h32m26s. The saved best checkpoints correspond to steps 23,500 (M4b), 17,000 (M4d) and 26,000 (M4c).
- M4b unfiltered L/R RMSE 49.37/57.26 vs M2a 18.23/36.24. Catastrophic low-confidence predictions drive values; threshold evaluation reported separately. Human found incorrect legacy L/R labels. Confidence gates cannot repair high-confidence failures.
- PB24 clip: experiments/CP13_FinalOptimization/videos/PB24_second_evaluation_60s.mp4 (source private recording, reported starting 60s; verify exact extraction provenance), 60s/1800 frames.

## CP14/CP15

Annotation GUI deployed locally; user reviewed >90 images, corrected or marked reviewed, found legacy manual label errors. Low quality precluded wrist/digit annotation; keep GUI. Preserve private SQLite and exports separately; source labels and final model-training labels not overwritten by GUI. The archived database passed SQLite integrity checks. Of 131 distinct edited image paths, 130 were marked reviewed.

CP15 experiments/CP15_FinalModelSelection/final_pose_metrics_pcutoff05.csv, comparison_videos/video_detection_coverage.csv, two four-panel MP4s successfully rendered (30 MB/60 MB respectively). All four models already had existing inference CSVs; repeated litpose predict skipped rather than recreated them, so verify checkpoint provenance. Manual review confirms no clear intensive-training advantage. See main README for chosen model and frames.

## Retention

Keep original configurations, scripts, split manifests, logs, model identity hashes, metric tables, raw predictions, annotation review exports, actual examples and failure records. Preserve originals until inventory and byte-level backup verification. Do not commit cache files, full raw datasets or large checkpoints to ordinary Git; archive privately. Earlier reports occasionally overstated success: terminal outputs and actual verified files take precedence.

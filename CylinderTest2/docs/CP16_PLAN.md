# CP16 — Behavioral Detection and Validation

**Status: not started successfully.** Initial CP16a preflight recognized seven mandatory RF source pairs but optional 1041 failed exact source_video label matching; manifest not written. Subsequent inline command failed before successful inference. Use standalone launcher after cleanup. It excludes 1041 explicitly until source and label provenance is resolved. No new pose training or annotations authorized.

## Inputs and provenance

- Selected model: experiments/CP09_MouseIdentity/models/M2a_MouseViT_768 (17 landmarks).
- Original DLC project: external Subset9 archive (`DLC_ROOT`).
- RF V4 archive under that root: touch_classifier_snapshot_6200_retrained_1030_1036_plus1041_v4. Original joblib SHA256 171346a42765fa78b9259bfd885025dcc5c26825d17bb4148fe5a0aafd423e76.
- Original RF code: [CylinderTest RF V4](../../CylinderTest/Kinematics/RF-ContactDetection/README.md); portable joblib SHA256 97ee8bb6389cdb15a98ba1cc17ce85edd18fc16613dc738d50ee85dcdc71d09f (training metadata stripped; original retained separately).
- Exact seven source pairs (1030–1036) stored in archived training_request.json; raw files under the archived camera-1 directory and camera-2. Identical source basenames across cameras; use unique copies / filenames. Check sync, source sizes and frame counts. Equal counts do not prove synchronization.
- 1041: 300 reviewed frames in RF training summary (L16/R14 positives). Original hard-example policy: all approved positives, hard negative sample weight 1/3; event97 both touch per review. Use archived exact 23,157 combined labels, not separate 286-row candidate file. Resolve source identity from source_run, metadata, existing H5 hashes and original video mapping before inclusion; never guess timestamps.
- reviewed_frame_labels.csv columns: source_video, clip_id, review_id, event_id, event_type, manual_verdict, label_origin, frame1, frame2, left_contact, right_contact, source_run, label. Labels contact/no_contact. Preserve frame1/frame2 mapping, do not assume equality.

## Checking archived inputs

From CylinderTest2 in the Linux `mightymouse` environment, set `CYLINDERTEST2_ROOT` to the directory containing the archived experiments and `DLC_ROOT` to the original Subset9 project. The portable classifier alone lacks the required training metadata.

```bash
python tools/cp16_inference.py --root "$CYLINDERTEST2_ROOT" --dlc-root "$DLC_ROOT" --preflight-only
```

Preflight creates a run directory and writes a manifest after checking the seven pairs. Review the manifest and confirm synchronization before any inference. To resume an approved run, replace `--preflight-only` with `--run "$RUN_DIR"` using the printed directory.

## Planned staged comparisons

1. B0 original snapshot6200 + existing RF V4: confirm historical behavior and feature pipeline reproducibility on same recordings.
2. B1 M2a raw pose + unchanged RF V4: confirm required landmark names, units, columns, coordinate bounds, frame indices, camera synchronization, preprocessing and feature schema. Adapt LP CSV to trusted DLC HDF format if needed. Do not silently threshold or renormalize confidence. Original RF uses DLC likelihood and new confidence may be differently calibrated.
3. B2 M2a + retrained RF: rebuild identical reviewed frame samples and hard-negative weights; evaluate on grouped held-out recordings/animals. Original RF reported 52 raw features per paw, imputation/missingness expansion (98 features), cylinder geometry, snout and tail base, likelihood and temporal features. Verify actual code/model schema before use. Preserve original RF unchanged.
4. B3 optimize per-paw spatial gate, identity continuity and short uncertain-state handling with both cameras. Compare each change independently. Do not equate missing paw with non-contact. Static cylinder geometry must be verified per view; avoid smoothing mouse motion indiscriminately.
5. B4 dragging: design per-paw contact-maintained downward movement criteria using available anatomy and camera geometry. Distinguish release/fall, normal sliding and dragging based on reviewed evidence; cannot infer true 3D without calibration. Avoid new labeling unless explicitly approved.

## Validation

Excel markers: skriptstoPython/CylinderValidationPawtouch/excel_manual_markers_normalized.csv under DLC root. 1,633 markers, 105 recordings: 1,053 finished (72 recordings), 560 not_finished (32), 20 not_specified (1). Finished touch events 1,050 (826 both, 171 left, 53 right); 104 drag markers (22 left, 82 right). Touch and drag can have opposite paw labels. Completed recordings allow event-based evaluation subject to completeness audit; unfinished markers are not true negatives. Use explicit one-to-one event matching and tolerance sensitivity ±0.5/±1s for coarse timestamp markers, not exact onset precision.
- Frame-level adjudication: original touch_tests_6200_roi05/0_1079_2025-08-09_13-01-59/manual_events_1079_final_adjudicated.csv 29 rows mixing confirmed and provisional; corrected phases file contains only two phases for event 34 (left then both). Preserve provenance; count phase transitions separately.
- Freeze recording/animal holdout before tuning. Exclude RF training animals 1030–1036, 1041, and development cases if used for optimization (e.g. 1038,1079). Audit overlap versus pose training; an RF-independent recording is not necessarily pose-independent. Preserve grouping across sessions/cameras.
- Evaluate L/R/bilateral event precision, recall and F1, missed/extra events, time error where frame-level truth exists, count agreement and lateralization agreement, uncertainty coverage, per-animal variation. Report same denominators and missing-detection behavior. Separate both episode from simultaneous contact and first-touch identity. Compare drag counts and labels independently. Do not claim validated onset/offset from coarse markers.

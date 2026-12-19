# Historical cylinder benchmark

Compare saved predictions against the original [Subset9 snapshot 6200](../DLC-Network/Subset9/) and [Random Forest V4](../Kinematics/RF-ContactDetection/) on the same observations. These tools run the [original pose scorer](../DLC-Network/validation/) and [original event matcher](../Kinematics/RF-ContactDetection/validation/). They do not train models or run inference.

## Reference results

| Forepaw endpoint | DLC6200 |
|---|---:|
| Displayed, all 17 landmarks | 2,865/4,080 |
| Forepaws displayed | 321/480 (66.88%) |
| Anatomical left / right displayed | 166/240 and 155/240 |
| Correct among displayed | 96.88% |
| Combined localization | 76.81% |
| Visibility F1 | 88.20% |

The six pairs contributed 20 time points per camera, yielding 240 selected images. A correct localization counts once. Near and wrong points count against accuracy. Combined localization divides correct points by displayed points plus visible misses. Rates are calculated per rater and then averaged. Coverage alone cannot establish accuracy.

| Event endpoint | DLC6200 + V4 |
|---|---:|
| Matched markers | 794/865 (91.79%) |
| Correct class among matches | 657/794 (82.75%) |
| Correct class among all markers | 657/865 (75.95%) |
| Correct left / right / both among all markers of that class | 14/128, 4/48, 639/689 |

The low unilateral scores matter when comparing models for asymmetry. Manual timestamps are sparse. Unassigned episodes cannot establish the false-positive rate. The [confusion matrix](../Kinematics/RF-ContactDetection/validation/confusion_matrix.csv) and [timestamp windows](../Kinematics/RF-ContactDetection/validation/temporal_coverage.csv) describe distinct analyses.

## Public checks and private inputs

Run commands from `CylinderTest/Benchmark/` with Python 3.10 or later. Public tests use only the standard library. The scoring environment tested here used Python 3.13, NumPy 2.3.5, pandas 2.3.3 and scikit-learn 1.7.2. The video audit also needs FFmpeg and ffprobe.

```bash
python3 -m unittest discover -s tests
```

[protocol.yaml](protocol.yaml) uses JSON syntax, a YAML subset. It pins the frame identities, image hashes, dimensions, landmark names, normalized marker fields and archived run hashes. [reference_results.json](reference_results.json) binds the reference to that file. Keep both immutable for version 1. Create a separate version for a different cohort or scoring rule.

Request the restricted thesis validation archive from the lab data custodian. On the import Mac the existing private workspace is available from this directory as `../../CylinderTest2/local_only/thesis`. See `BENCHMARK_LOCATIONS.md` in that private workspace for server locations. For another workstation use an external directory or the ignored `private/` folder. Keep all intermediate files, including run manifests and reports with identifiers, private.

```text
archive/
  original/dataset.json
  original/images/<frame_id>.png
  original/predictions.csv
  B_final/markers.csv
  B_final/manifest.json
  runs/<recording>/run_metadata.json
  runs/<recording>/touch_frame_predictions.csv
```

Run directories may be stored elsewhere. Update only the run directory paths in the manifest after moving the archive. Relative paths resolve against the manifest. Marker fingerprints use the eight fields in the [annotation specification](../Kinematics/RF-ContactDetection/validation/README.md), preserving text formatting but ignoring row order and additional columns.

## 1. Check for reuse

Use [the manifest template](dataset_manifest.example.csv) for the evaluation cohort and the union of training, tuning and prior review data. Use complete canonical animal and recording IDs. Supply image SHA-256 values where available.

```bash
D=../../CylinderTest2/local_only/thesis
mkdir -p private
python3 overlap.py --evaluation private/evaluation.csv --development private/development.csv --output private/overlap.csv
```

The screen checks exact matches after trimming whitespace and ignoring case. Blank identifiers yield unknown where a match cannot be ruled out. Missing sessions and aliases require manual investigation. One of the six pose animals occurred in a development session. Historical event exclusions also cannot guarantee animal independence.

Keep the historical denominators fixed. Report development comparisons such as the [147-image CP15 split](../../CylinderTest2/validation/README.md) and seven-animal CP16 studies separately. For an independent test, reserve previously unseen animals before tuning, record synchronization evidence and obtain fresh blinded annotations. Use a separate protocol and reference for that study.

## 2. Evaluate pose

Use one row per frame and landmark in a CSV with columns `frame_id,bodypart,x,y,likelihood`. Match the IDs in dataset.json and all 17 names in the protocol. Use original image pixel coordinates and anatomical sides. Explicitly supply `nan` for absent predictions. Do not invent scores for missing landmarks. Each of the 4,080 keys must occur once. Only in-bounds points with likelihood at least 0.5 appear.

```bash
python3 evaluate_pose.py --dataset "$D/original" --model DLC6200 --output private/baseline
R=private/review
python3 review.py prepare "$D/original" private/candidate.csv "$R"
python3 evaluate_pose.py --dataset "$R" --model Candidate --output private/coverage
python3 review.py audit "$R"
python3 review.py serve "$R" 1 shown --port 8791
```

Give each independent rater only the local link printed by the server. Keep model names and previous decisions hidden. Use one process per rater and phase. Rater 2 uses `2 shown --port 8792`. Stop with Ctrl-C and repeat the same command to resume. Each decision saves automatically.

1. In `shown`, judge the ring center as correct, near or wrong. Missing records an incomplete assessment. Resolve it with the original rater before scoring.
2. Repeat with `hidden` for both raters. Judge visibility with no overlay.
3. After both passes, repeat with `extra` for each rater to assess visibility of every point marked wrong by either person. The original positional ratings remain intact.

Never transfer ratings from another model. The scorer checks for complete reviews, identical prediction hashes and the required supplementary items. The original agreement implementation needs nonempty review groups. Models with an entirely empty phase may only support coverage reporting.

```bash
python3 review.py audit "$R"
python3 evaluate_pose.py --dataset "$R" --model Candidate --score --output private/scored
```

## 3. Evaluate contacts

The 58 historical camera pairs used a zero-offset assumption. All 116 streams had silent audio and lacked capture-time tags. Equal durations or relative timestamps do not prove alignment. Only the exact archived prediction and metadata hashes permit historical replay without new timing evidence.

```bash
python3 evaluate_contacts.py --model "DLC6200 + RF V4" --manifest "$D/B_final/manifest.json" --annotations "$D/B_final/markers.csv" --output private/replay
```

Before paired inference, audit acquisition evidence on the host with the original video paths. Set `RUNS` to the private root of the historical per-recording folders.

```bash
python3 pairs.py --markers "$D/B_final/markers.csv" --runs "$RUNS" --out private/timing
```

Review each JSON record, including failed probes, timestamps, common frame counts and audio. The audit never certifies synchronization. Stop if alignment is unresolved. For new results, a reviewer must document verified alignment to the manual time base for every pair. Add `"alignment_verified": true` and a nonempty `"sync_evidence"` reference to each recording in the candidate manifest. The program checks this declaration. A human must verify the supporting evidence.

Use the [original manifest format](../Kinematics/RF-ContactDetection/validation/README.md). Provide separate run directories, a consistent `touch_model_sha256`, `fps` of 30 and `frames_analyzed` in each metadata file. Each prediction CSV needs consecutive zero-based `frame1` and binary `predicted_left_rearing_gated` and `predicted_right_rearing_gated` columns. Record the pose checkpoint, RF version, preprocessing and any offsets with the run. Replace the replay manifest, model name and output directory in the command above.

Active segments shorter than three frames are filtered before bridging gaps of at most two frames. Matching maximizes chronological one-to-one assignments within one second, then minimizes time distance and class mismatches. Reusable contact windows are reported separately.

## 4. Compare models

Pass one or more result JSON files, with unique model names within each benchmark. Use a fresh output directory for each command.

```bash
python3 compare_models.py private/coverage/pose.json private/replay/contacts.json --output private/comparison
```

Open `report.md` alongside `comparison.svg` and `comparison.csv`. The reference is included automatically. Replace the coverage file with `private/scored/pose.json` after review. Missing outcomes stay blank. Differences are percentage points and carry no claim of statistical significance.

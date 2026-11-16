# Review of the 2021 kinematics code before reuse

[Kinematics approach](README.md) · [Source DOI](https://doi.gin.g-node.org/10.12751/g-node.0ql8po/) · [Published source](https://gin.g-node.org/doi/KinematicAnalysis)

Reviewed four notebooks, source README, FPS table, and license from published archive revision **`6b798e46bf1d22c198e0407dfabc7974c25d1e5f`**, together with Ziolkowski's thesis, especially A1 and §§2.2–2.4/4.3. Cell numbers below are **one-based notebook positions**, including Markdown cells, not execution counters. This is a static audit; saved outputs were not treated as reproduced results. The upstream notebooks were not edited or executed.

## Findings

| Finding | Archived source evidence | Required change |
| --- | --- | --- |
| Extraction syntax error | Notebook 1, cell 31, source line 78: the column-mismatch `print` ends with a dot and lacks a closing parenthesis. Static parsing reports an unclosed parenthesis. | Repair the statement before running the batch cell. |
| Windows paths and parsing | Notebook 1 cell 2 defines personal `C:/Users/franz/...` directories; cell 31 extracts file/group names with backslash splitting. Notebooks 2–3 also use absolute Windows paths. | Use `pathlib.Path`, configurable input/output/FPS locations, and explicit group metadata. |
| Colab and CUDA assumptions | Notebook 4 cells 1–2 set `device = 'cuda'`, install Captum in a cell, and mount Google Drive. Cell 6 hard-codes `/content/drive/MyDrive/...` paths. | Make Colab optional, specify dependencies separately, and select/test CPU, MPS, or CUDA explicitly. |
| Fixed study groups | Notebooks 2–3 enumerate 15 labels, including `MOPstroke_P3`, `MOPMOSsham_P28`, and `WMsham_BL`, and use a fixed label encoder. Notebook 4 compares two selected P3 groups and assumes two classes. | Use a manifest with video ID, animal ID, group, time point, trial, and FPS. Derive class labels from the requested comparison. |
| Fixed landmark positions and dimensions | Notebook 1 cell 6 reads beam points at columns 45/46 and 51/52; limb functions use positional columns too. Notebook 4 cell 20 reshapes to `(n, 100, 45)`; later model/attribution code assumes 15 landmarks, three quality bands, and 100 frames. | Validate named landmark/coordinate columns and derive dimensions from schema/configuration. Fail on missing/reordered landmarks. |
| Fixed geometry and event rules | Notebook 1 cells 6/9/10 assume 120 cm beam length, `1080 - y`, a 115 cm finish, start heights −1.3 to 0.5 cm, fall heights −2.3 cm, ±0.3 cm stop tolerance, 10-second stop/disappearance rules, 60-second timeout, and 0.9 likelihood. | Expose named parameters with units and historical defaults; validate beam geometry and direction. The 1080 constant cancels in the later beam-relative y difference, so it is not by itself proof of incorrect final heights. |
| FPS delimiter/schema mismatch | Published `fps_file.csv` uses semicolons and a units row. Notebook 1 cell 31 and notebook 4 cell 7 call `line.split(',')`, skip two rows, and use positional fields. Video matching strips `_cropped` and depends on exact prefixes. | Parse an explicit schema/delimiter, handle the units row, validate unique IDs and positive FPS, and reject missing matches. |
| Fixed timing/interpolation and hidden state | Notebook 1 cells 14–15 interpolate each trajectory to 1,000 samples and detect minima with `order=20`. Traversal fallbacks search 30-frame ranges. Functions depend on global `fps`, `group`, and output settings. | Express temporal windows in seconds/FPS where appropriate and pass configuration explicitly. Check short/all-missing trajectories, absent starts, and zero-distance trials. |
| Angle error and stride definition | Thesis §4.3, p. 34 explicitly identifies an elbow-angle error near 180°. Notebook 1 cell 12 contains angle-orientation rules. Cells 14–15 use adjacent-row paw x differences at detected stance onsets for stride-related values. | Validate angles against synthetic and manually checked poses. Verify the intended stride definition against displacement between successive stance onsets; do not silently preserve an erroneous definition. |
| Feature split/model-selection design | Notebook 2 cell 10 and notebook 3 cell 11 use random row-level 80/20 splits without animal grouping. Notebook 3 selects the highest test-accuracy model across 100 runs. | Split by animal; select models using validation folds and reserve a final independent test set. Record IDs and seeds. |
| Overlapping-episode leakage risk | Notebook 4 cells 16–19 create overlapping windows before shuffling/splitting episodes 90/10, without video/animal grouping in the split. | Separate animals/videos first, then create windows within each partition. Preserve episode provenance. Keep scaling fitted on training only, as cell 20 already does. |
| Test metric covers one batch | Notebook 4 cell 38 uses `next(iter(test_loader))` and returns that batch's loss/accuracy. | Evaluate all batches and aggregate by sample count. Check sampling and dropped batches before interpreting test curves. |
| Historical APIs and output contract | Notebooks 2–3 import `plot_confusion_matrix`; notebook 1 uses legacy NumPy missing-value aliases. Notebook 4 cell 39 comments out checkpoint saving. Extraction writes `res_file.csv`, while A1 publishes `features.csv`. | Pin/test dependencies, update removed APIs, enable model/scaler/label/split persistence, and standardize outputs. A DLC pose-training environment is not automatically a tested environment for these classifiers. |

## What to remove, parameterize, and retain

**Remove from the reusable execution path:** personal paths, mandatory Drive mounting/in-cell installation, OS-specific filename splitting, fixed disease labels/comparisons, and unconditional CUDA selection. Keep historical cohort mappings in the cited archive or an optional example manifest, not in core calculations.

**Parameterize rather than delete:** physical calibration, landmark schema, traversal direction, quality thresholds, start/end rules, step detection, window lengths/overlap, model hyperparameters, outputs, and random seeds. Changes to these settings alter the analysis and need recording with the results.

**Retain with attribution:** documented feature definitions, units, methodological rationale and historical defaults, authorship, source DOI, and CC BY-NC-SA 4.0 licensing for imported/adapted archive code. Do not present archived notebook outputs as results for new recordings.

## Suggested implementation order

1. Define a manifest/configuration schema; keep per-video feature extraction independent of experimental class labels.
2. Fix syntax/FPS blockers and select landmarks by name; validate input and output schemas before batch processing.
3. Check geometry, traversal rules, joint angles, and stride definitions on manually reviewed examples. Record original versus corrected behavior.
4. Add animal/video-separated classification and whole-test-set metrics; make GRU device and dimensions configurable.
5. Publish adapted code with source licensing, an environment specification, and explicit changes from the archive.

This review records findings in the unmodified archive. A reusable implementation is now provided separately in [rbkinematics](rbkinematics), with [run instructions](USAGE.md), [explicit numerical changes](CHANGES_FROM_THESIS.md), and [validation results](VALIDATION.md). A read-only source clone and audit notes remain under ignored `local-projects/kinematics-audit`; the original study datasets and notebooks are not redistributed here.

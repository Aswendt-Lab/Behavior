# Rotating Beam kinematics and downstream analysis

[Assay overview](../README.md) · [DLC pose models](../DLC-Network/README.md) · [Example videos and pose exports](../DLC-Network/examples/README.md) · [AI handover](AI_HANDOVER.md)

Two analysis pipelines are kept separately here. Both consume DeepLabCut tracking of the same **15 mouse and four beam landmarks**. They do not replace or retrain the DLC pose network. `GRUclassifier` includes a trainable downstream behavioral classifier; `PCAstats` includes feature extraction and exploratory/statistical analyses. No fitted study-specific GRU or PCA/classification model is bundled.

| Folder | Main purpose | Starting point | Status |
| --- | --- | --- | --- |
| [RBkinematics-GRUclassifier](RBkinematics-GRUclassifier/README.md) | Thesis-derived, configurable extraction of 221 features, eight feature classifiers, and a coordinate-based GRU | [Run instructions](RBkinematics-GRUclassifier/USAGE.md), [definitions](RBkinematics-GRUclassifier/CHANGES_FROM_THESIS.md) | Reusable implementation with analytical/synthetic tests and real-file consistency checks; biological accuracy still needs manual validation |
| [RBkinematics-PCAstats](RBkinematics-PCAstats/README.md) | Related extraction with additional features, paired/group statistics, FDR correction, PCA, outlier diagnostics and L1 feature selection | [Local guide](RBkinematics-PCAstats/README.md), [upstream guide](RBkinematics-PCAstats/UPSTREAM_README.md) | Source scripts imported unchanged at a pinned revision; known reuse issues remain documented |

The folders are named for their principal downstream analysis, not for different pose networks or mutually exclusive feature sets. The first also supports statistics-ready feature export and conventional classifiers; the second also contains classifiers. Keep each pipeline's outputs and definitions identifiable.

## Sources and relationship

**GRUclassifier** adapts Ziolkowski F, Kloubert S, Fritz V, Wieters F, Aswendt M (2021), *Kinematic Analysis of Sensory Motor Deficit after Experimental Stroke*, [GIN DOI: 10.12751/g-node.0ql8po](https://doi.gin.g-node.org/10.12751/g-node.0ql8po/), archive revision `6b798e46bf1d22c198e0407dfabc7974c25d1e5f`. The accompanying bachelor thesis, Appendix A/page A1, lists the original extraction, feature-classification, random-forest and recurrent-classifier notebooks. Its historical methods, limitations and resources are explained in the [component README](RBkinematics-GRUclassifier/README.md). The executable adaptation deliberately changes several definitions; it is not an exact reproduction of the original notebook results.

**PCAstats** imports the rotating-beam analysis portion of [Aswendt-Lab/Behavioural_analysis](https://github.com/Aswendt-Lab/Behavioural_analysis/tree/9bc7ae76faffccf11448aef140a43ca6b5761f27/RotatingBeam/Deeplabcut_Analysis), revision `9bc7ae76faffccf11448aef140a43ca6b5761f27` (3 May 2026). The extractor credits Franziska Ziolkowski and Motahare Mousavi. It follows related thesis-style extraction and adds newer measurements and cohort analyses. The [source manifest](RBkinematics-PCAstats/SOURCES.json) records every imported file's original location and checksum. The upstream repository's older multi-assay scripts, study datasets, MRI material and generated figures are not imported.

## Important methodological differences

| Area | GRUclassifier implementation | Imported PCAstats implementation | Consequence |
| --- | --- | --- | --- |
| Input metadata | CSV/HDF5; explicit manifest with actual FPS, animal, group, timepoint and partition | CSV; group folders `sham_stroke`/`tDCS_stroke` and filenames such as `12_617_4_60.0_crop...` | Our published example names load as pose tables but do not satisfy PCAstats' metadata parser. It is not a drop-in batch workflow for those files. |
| Beam geometry | Confidence-filtered median endpoints; projection onto an orthonormal beam frame; configurable traversal direction | Median endpoints before likelihood filtering; subtract beam line from y, offset x and rescale | Rotation and slope subtraction are different transforms. Angles, heights and distances can differ, especially for tilted recordings. Neither performs full perspective calibration. |
| Missing coordinates | Confidence masking; short internal interpolation for gait cycles; long/edge gaps remain unknown | Bidirectional interpolation and Savitzky–Golay smoothing; cycle preprocessing can fill longer gaps | Interpolating uncertainty can change apparent gait. The imported five-frame per-side interpolation limit fills a ten-frame gap completely in a reproduced probe. |
| Gait cycles | PCHIP interpolation at a configured time-based rate; complete consecutive stance-onset cycles; no cycles crossing long unknown gaps | Dense cubic interpolation, local minima and several frame-based detection windows | Detection can respond differently to FPS and missing paw observations; stride and timing summaries are not interchangeable. |
| Traversal selection | Physical beam-span start checks, explicit failed starts, configurable duration-based fall/stop/disappearance rules | Related but different start/end rules; no detected start returns frame zero | Different selected intervals change time, speed, event counts and all other summaries. |
| Joint angles | Unsigned 0–180° inner angles | Also unsigned 0–180° inner angles | Angle convention is shared; geometry, smoothing and selected frames can still change values. |
| Hindlimb drops | Below-threshold runs with configurable minimum duration; NaNs break runs | Ignores first ten frames and counts below-threshold run onsets without the same minimum-duration rule | A matching feature name does not imply the same event definition. |
| Feature scope | Fixed 221-name schema: speed, posture, six joint summaries, gait, contact, drops | Overlapping features plus head–neck angle, slips, pauses, symmetry/coordination measures and an exploratory composite index | New features may be useful; their definitions and validation should remain explicit. The composite currently averages differently scaled quantities. |
| Prediction | Animal-separated train/validation/test partitions; feature models or coordinate GRU; saved preprocessing/model metadata | L1 feature selection and performance estimates from cross-validation, with outcome-statistics prefiltering | If prefilter statistics use the same animals later tested, selection can leak test information. Do not interpret exploratory separation as independent predictive validation. |
| Group statistics | Not a full paired/longitudinal inference suite | Paired comparisons, pooled late-day comparisons, effect sizes, FDR, PCA and outlier diagnostics | These are the principal complementary additions, but cohort defaults, exclusions and day pooling require explicit decisions. |

See [GRU numerical definitions](RBkinematics-GRUclassifier/CHANGES_FROM_THESIS.md) and [PCAstats review](RBkinematics-PCAstats/SOURCE_REVIEW.md) before comparing values. Neither implementation has been established as more biologically accurate by a manually annotated head-to-head evaluation. Software tests establish defined behavior, not scientific superiority.

## Running and choosing a pipeline

Use **GRUclassifier** for manifest-driven extraction or downstream prediction on a new study. Use **PCAstats** to inspect/reproduce its documented analysis approach with inputs satisfying its original contracts. Its outstanding issues are retained rather than silently fixed during import.

All commands in the component guides assume the `Behavior` repository root. The previous `RotatingBeam/Kinematics/run.py`, environment and package have moved under `RBkinematics-GRUclassifier`; update saved commands and external imports accordingly. The Python package name remains `rbkinematics`.

Raw recordings and pose outputs are available in [DLC-Network/examples](../DLC-Network/examples/README.md). Those examples are suitable for processing/quality checks; they do not provide the animal/day/treatment labels or independent outcome annotations needed for either study-level inference or supervised training. Do not invent metadata to report a biological result.

The current pose model is recovered **shuffle 9 / 150000**. Its MPS conversion fidelity is documented separately from these downstream analyses. Lower paw confidence, sparse right-beam confidence in SP, and changed model variants can affect both pipelines. Keep the original model/scorer/hash, actual FPS, thresholds, calibration, selected interval and feature-definition version with each analysis. Display cutoffs do not filter exported predictions.

## Validation and future AI use

- [GRUclassifier validation](RBkinematics-GRUclassifier/VALIDATION.md) distinguishes analytical tests, synthetic classifier/GRU runs, real CSV/HDF5 consistency and untested hardware/scientific claims.
- [PCAstats validation](RBkinematics-PCAstats/VALIDATION.md) records source integrity, import/help checks and the specific loader/interpolation probes. Full cohort analyses and classifiers are not validated by this import.
- [AI_HANDOVER.md](AI_HANDOVER.md) records exact entry points, environments, output contracts, known issues, test commands and a staged development plan. Read it before adapting either implementation.

## Licensing

The components retain separate source licenses: **CC BY-NC-SA 4.0** for [GRUclassifier](RBkinematics-GRUclassifier/LICENSE), and the upstream **GPL v3** license for [PCAstats](RBkinematics-PCAstats/LICENSE). Notices preserve authorship and source revisions. The repository's top-level Apache license does not replace those terms. Keep attribution and component boundaries; investigate the shared source lineage before combining code under a single license. Original study data and the private thesis PDF are not redistributed here.

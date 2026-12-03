# Technical validation

## Objective

The original Random Forest V4 inference workflow was
adapted into a portable interface.

The calculation logic was preserved while removing
unused development functions and internal paths.

Internal training metadata was removed from the
distributed model without retraining its classifiers.

## Reproduction test

Archived DeepLabCut Snapshot 6200 predictions from
one paired-camera recording were used as input.

The original and portable Random Forest outputs were
compared across the full common frame range.

| Metric | Result |
|---|---:|
| Original video frames per camera | 10090 |
| Common analyzed frames | 10089 |
| Frame rate | 30 FPS |
| Compared output columns | 24 |
| Changed left contact states | 0 |
| Changed right contact states | 0 |
| Changed bilateral contact states | 0 |
| Identical contact episodes | 47/47 |
| Numerical comparison tolerance | 1e-12 |

All 24 output columns agreed within the specified
comparison tolerance.

## Predicted event distribution

| Contact class | Episodes |
|---|---:|
| Left | 16 |
| Right | 3 |
| Bilateral | 28 |
| Total | 47 |

The original and portable pipelines produced identical
event inventories.

## Interpretation

The results demonstrate reproducibility of the
Random Forest inference on the tested archived
DeepLabCut inputs.

They do not demonstrate scientific classification
accuracy or generalization to independent recordings.

The complete video-to-contact workflow using the
distributed models has not yet been jointly verified.

The original pipeline may produce an All-NaN slice
warning when rearing information is unavailable.
This behavior was retained during the adaptation.

## Supporting files

- [Machine-readable report](validation_report.json)
- [Model provenance](models/SOURCES.json)
- [Integrity checksums](SHA256SUMS)

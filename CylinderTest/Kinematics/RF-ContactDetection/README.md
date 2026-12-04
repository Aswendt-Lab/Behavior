# Random Forest-based forepaw contact detection

This workflow detects forepaw wall contacts in mouse
cylinder test recordings using paired DeepLabCut predictions.

The model was developed as part of the bachelor's thesis
"Markerless pose estimation for automated analysis of
the cylinder test".

## Model overview

| Parameter | Value |
|---|---|
| Model version | V4 |
| DLC checkpoint | 6200 |
| DLC iteration | 16 |
| Classifiers | Two independent Random Forests |
| Trees per classifier | 600 |
| Input features per classifier | 52 |
| Scikit-learn version | 1.7.2 |
| Camera views | Two |

The classifiers independently predict wall contacts
of the left and right forepaw.

The workflow includes feature extraction, classification,
temporal postprocessing, spatial filtering and event
aggregation.

## Getting started

- [DeepLabCut installation](../../DLC-Network/INSTALLATION.md)
- [Contact detection instructions](HOWTO.md)
- [Model development and methods](METHODS.md)
- [Technical validation](VALIDATION.md)

## Outputs

- Frame-level contact probabilities
- Binary contact predictions
- Spatial ROI filter results
- Contact intervals and predicted paw classes

## Limitations

The model detects wall contacts but does not distinguish
stable touches from paw drags.

Unilateral contacts may be incorrectly classified as
bilateral contacts.

The workflow requires synchronized camera recordings
and assumes zero temporal offset between camera views.

The model is intended to support manual behavioral
assessment rather than replace it.

## Model provenance

See [models/SOURCES.json](models/SOURCES.json).

The distributed inference model contains the original
trained classifiers. Internal training metadata was
removed without retraining the classifiers.

The original training artifacts are retained separately.

## Manual review and model training

- [Manual contact review](review/README.md)
- [Training new classifiers](training/README.md)

## Scientific validation

- [Validation instructions](validation/README.md)
- [Historical reproduction report](validation/reproduction_report.json)
- [Paw classification matrix](validation/confusion_matrix.csv)
- [Temporal contact coverage](validation/temporal_coverage.csv)

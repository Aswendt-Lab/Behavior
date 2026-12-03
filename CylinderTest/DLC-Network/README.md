# DeepLabCut Network

Markerless pose estimation for the mouse cylinder test.

The model was developed as part of the bachelor's thesis
"Markerless pose estimation for automated analysis of
the cylinder test".

## Available model

| Model | Architecture | Landmarks | Checkpoint |
|---|---|---:|---:|
| [Subset9](Subset9/README.md) | ResNet-50 | 17 | 6200 |

The model predicts nine anatomical keypoints and
eight cylinder reference landmarks.

## Getting started

1. Follow the [installation instructions](INSTALLATION.md).
2. Prepare a local DeepLabCut project.
3. Analyze cylinder test recordings.
4. Generate labeled videos and inspect the predictions.

Detailed instructions are provided in [HOWTO.md](HOWTO.md).

## Documentation

| Resource | Description |
|---|---|
| [INSTALLATION.md](INSTALLATION.md) | Software requirements and environment setup |
| [HOWTO.md](HOWTO.md) | Video analysis and visualization |
| [METHODS.md](METHODS.md) | Model development and training |
| [VALIDATION.md](VALIDATION.md) | Technical model verification |
| [Subset9](Subset9/README.md) | Model files and landmark definitions |

## Model performance

The distributed inference checkpoint contains the
same model parameters as the original full checkpoint.

The checkpoint size was reduced from 279.99 MiB
to 93.33 MiB without modifying the model parameters.

Both checkpoints produced identical predictions
on 320 tested video frames in the same environment.

This technical verification does not establish
localization accuracy on new experimental datasets.

## Further development

The original training dataset and full training
checkpoint are retained separately.

Contact the laboratory regarding access to the
training archive.

## Related resources

- [DeepLabCut documentation](https://deeplabcut.github.io/DeepLabCut/)
- [Cylinder Test overview](../README.md)
- [Supporting tools](../Tools/README.md)
- [Kinematic analysis](../Kinematics/README.md)

## Scientific model validation

See the [validation workflow](validation/README.md) for dataset preparation, independent manual review and statistical evaluation.

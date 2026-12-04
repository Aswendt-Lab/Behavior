# CylinderTest – Subset9

A DeepLabCut model for markerless pose estimation in
mouse cylinder test recordings.

The model was developed as part of the bachelor's thesis
"Markerless pose estimation for automated analysis of
the cylinder test".

## Model overview

| Parameter | Value |
|---|---|
| Architecture | ResNet-50 |
| Backbone | resnet50_gn |
| Engine | PyTorch |
| Training iteration | 16 |
| Snapshot | 6200 |
| Shuffle | 1 |
| Training fraction | 90% |
| Anatomical keypoints | 9 |
| Cylinder reference landmarks | 8 |
| Total landmarks | 17 |
| Checkpoint size | 93.33 MiB |

## Landmark definitions

### Anatomical keypoints

- hindpaw_left
- ankle_left
- hindpaw_right
- ankle_right
- forepaw_left
- forepaw_right
- snout
- tail_base
- tail_tip

### Cylinder reference landmarks

- cyl_top_left
- cyl_top_right
- cyl_top_front
- cyl_top_back
- cyl_bottom_left
- cyl_bottom_right
- cyl_bottom_front
- cyl_bottom_back

## Project preparation

Activate a compatible DeepLabCut environment and run:

    python prepare_model.py /path/to/cylinder_project

The script verifies the checkpoint checksum, creates a
local DeepLabCut project and adjusts the configuration paths.

The destination directory must not already exist.

## Checkpoint

The distributed checkpoint contains the original model
parameters and metadata. Optimizer and scheduler states
were removed to reduce the file size.

No additional training or modification of the model
parameters was performed during checkpoint preparation.

The checkpoint is intended for inference and may serve
as a starting point for further training.

The full training checkpoint is retained separately.

## Model integrity and validation

- [Model provenance](SOURCES.json)
- [Checkpoint checksum](SHA256SUMS)
- [Technical validation report](validation_report.json)
- [Validation documentation](../VALIDATION.md)

Verify the distributed checkpoint from this directory:

    sha256sum -c SHA256SUMS

## Limitations

The model was developed for the camera perspectives and
cylinder test setup used during the original experiments.

Performance on different experimental setups, camera
positions or recording conditions has not been established.

Pose estimation alone does not provide reliable automatic
classification of forepaw contacts or paw drags.

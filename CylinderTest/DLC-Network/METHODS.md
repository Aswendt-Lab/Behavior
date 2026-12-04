# Model development and methods

## Objective

The DeepLabCut model was developed for markerless
pose estimation in mouse cylinder test recordings.

The primary objective was to localize anatomical
keypoints and cylinder reference landmarks for
subsequent automated forepaw contact detection.

## Network architecture

The model uses the PyTorch implementation of
DeepLabCut with a ResNet-50 backbone (resnet50_gn).

The network generates spatial heatmaps for 17
landmarks. Location refinement is used to adjust
the predicted x and y coordinates.

Each landmark prediction consists of an x-coordinate,
a y-coordinate and a likelihood score.

## Landmark selection

The initial pose-estimation model included 26
anatomical landmarks.

Due to limited visibility and difficulties with
consistent annotation, a second model was developed
using nine anatomical landmarks.

Eight cylinder reference landmarks were subsequently
introduced to describe the position of the mouse
relative to the cylinder.

The final model includes 17 landmarks:

- Nine anatomical keypoints
- Eight cylinder reference landmarks

The complete landmark definitions are listed in
[Subset9/README.md](Subset9/README.md).

## Manual annotation

Video frames were manually annotated using napari
and the DeepLabCut plugin.

Annotation initially focused on clearly visible
landmarks and was progressively extended to more
challenging recording conditions.

When the intended reference point on a paw was not
clearly visible, the annotation was placed on a
visible part of the same paw.

If the paw could not be identified, the landmark
was left unlabeled.

## Iterative model refinement

Model predictions were visually inspected using
labeled videos generated with different likelihood
thresholds.

Frames containing localization errors, abrupt
coordinate changes or low-confidence predictions
were selected for further annotation.

Existing annotations were reviewed and corrected
where necessary.

New and revised annotations were inspected using
the DeepLabCut check_labels function before being
incorporated into subsequent training datasets.

The dataset was repeatedly revised and expanded.

## Final training iteration

Following the initial model development at
checkpoint 4200, an additional 504 manually
annotated frames were introduced to improve
coverage of additional recording conditions.

The final iteration-16 dataset consisted of
1,639 annotated images.

| Parameter | Value |
|---|---:|
| Annotated images | 1639 |
| Training images | 1475 |
| Test images | 164 |
| Training fraction | 0.9 |
| Shuffle | 1 |
| Final training checkpoint | 7000 |
| Selected checkpoint | 6200 |

Checkpoint selection was based on visual inspection
and quantitative evaluation, with particular
emphasis on forepaw localization.

## Training dataset availability

The final annotated dataset and original training
split have been preserved in a separate internal
training archive.

The archive contains:

- All 1639 referenced images
- Final merged annotations
- Reconstructed per-folder annotations
- Original generated training dataset
- Original train/test indices
- Full Snapshot 6200 checkpoint
- Original model configurations
- Integrity checksums

The training archive is not included in this
repository. Access is subject to laboratory approval.

Training directly from the reconstructed archive
has not yet been verified.

## Distributed model

The distributed model is based on Snapshot 6200.

Optimizer and scheduler states were removed to
reduce the checkpoint size without modifying the
model parameters.

The full and compact checkpoints produced identical
inference outputs across 320 tested frames.

See [VALIDATION.md](VALIDATION.md) for the technical
verification and its limitations.

## Downstream analysis

The DeepLabCut predictions provide the input for
feature extraction and Random Forest-based forepaw
contact detection.

The pose-estimation model itself does not classify
forepaw contacts or paw drags.

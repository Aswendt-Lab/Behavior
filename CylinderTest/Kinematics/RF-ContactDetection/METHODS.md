# Random Forest model development and methods

## Feature extraction

Features were extracted from two synchronized camera
views using DeepLabCut Snapshot 6200.

Each classifier receives 52 spatial and temporal features.

The anatomical landmarks used for feature extraction
are the corresponding forepaw, snout and tail base.

Eight cylinder landmarks provide spatial references.

Coordinates are normalized relative to the projected
cylinder geometry.

Additional features describe relative distances,
body orientation, forepaw position, rearing-zone
membership and cross-camera relationships.

Temporal features include centered coordinate
differences and rolling standard deviations over
five frames.

The cross-camera radial feature is a geometric proxy,
not a calibrated three-dimensional reconstruction.

## Cylinder geometry

Cylinder reference positions are estimated using
recording-wide median coordinates.

Predictions with likelihood >= 0.6 are initially used.

If fewer than 25 predictions are available for a
landmark, the likelihood threshold is reduced to 0.2.
At least five eligible predictions are required.

The rearing region is represented by a quadrilateral
constructed from four lateral cylinder landmarks.

Its boundaries are located at 25% and 75% along
the projected lateral cylinder edges.

## Classification

Two independent Random Forest classifiers were
trained for left and right forepaw wall contact.

| Parameter | Value |
|---|---|
| Number of trees | 600 |
| Maximum depth | 9 |
| Minimum samples per leaf | 8 |
| Minimum samples per split | 2 |
| Maximum features | sqrt |
| Splitting criterion | Gini |
| Bootstrap sampling | True |
| Class weighting | balanced_subsample |
| Random seed | 42 |
| Missing value imputation | Median |
| Missing value indicators | True |

Each classifier receives 52 input features.
Following imputation and the addition of missing-value
indicators, the fitted forests receive 98 features.

## Training dataset

The final V4 model was trained using reviewed candidate
intervals from seven paired-camera recordings and
additional hard examples from an eighth recording.

Uncertain annotations and overlapping reviewed frame
intervals were excluded during label preparation.

| Forepaw | Contact | No contact | Total |
|---|---:|---:|---:|
| Left | 4104 | 19053 | 23157 |
| Right | 4353 | 18804 | 23157 |

These counts describe the unweighted training labels.

Additional hard negative examples received a sample
weight of one third.

The model was trained on reviewed candidate intervals
rather than exhaustively annotated full recordings.

## Temporal postprocessing

| Parameter | Value |
|---|---:|
| Feature likelihood threshold | 0.6 |
| RF probability threshold | 0.5 |
| Centered median filter | 5 frames |
| Maximum filled gap | 2 frames |
| Minimum contact duration | 3 frames |

## Spatial filtering

An additional spatial rearing gate uses a separate
forepaw likelihood threshold of 0.5.

A spatial margin of 20 pixels is applied around
the estimated rearing polygon.

Evidence from either forepaw in either camera is
sufficient to permit a predicted contact.

A temporal tolerance of two frames in either
direction is applied to the spatial evidence.

The spatial gate is shared between both classifiers.
It does not independently establish which paw
is in contact with the cylinder.

## Contact episode aggregation

The union of left and right contact states is used
to identify contact episodes.

Continuous active segments shorter than three frames
are discarded before merging.

Remaining segments separated by no more than two
inactive frames are combined into a single episode.

These event-level merges do not convert the intervening
inactive frames into positive frame-level predictions.

An episode is classified as left, right or bilateral
according to the forepaw predictions within it.

Paw drags are treated as wall contacts, but are not
classified separately by the model.

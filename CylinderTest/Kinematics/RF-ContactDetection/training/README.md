# Training new Random Forest classifiers

This directory provides a portable training workflow
for forepaw wall contact detection.

## Prerequisites

- DeepLabCut Snapshot 6200 predictions
- Two synchronized camera views
- Completed manual contact reviews
- Scikit-learn 1.7.2

See [manual review](../review/README.md).

## Training from completed reviews

Create a training_manifest.json file:

    {
      "recordings": [
        {
          "id": "recording_01",
          "review_dir": "/path/to/completed_review_01"
        },
        {
          "id": "recording_02",
          "review_dir": "/path/to/completed_review_02"
        }
      ]
    }

Recording identifiers must be unique.

Run from the RF-ContactDetection directory:

    python training/train_classifier.py \
        --manifest training_manifest.json \
        --output new_rf_model

The output directory must not already exist.

## Training behavior

Two new Random Forest classifiers are fitted using
the hyperparameters of the reference model.

Existing fitted trees are not reused.

Only manually reviewed intervals contribute
supervised training labels.

Uncertain annotations and overlapping reviewed
frames are excluded.

All candidates must be reviewed before training.
Both contact classes are required for each forepaw.

## Improved annotation conversion

The portable training workflow excludes unreviewed
gaps between disjoint proposed and manually
selected contact intervals.

This differs from the original V4 label conversion,
which included these gaps as no-contact frames.

The original V4 model and its archived training
labels remain unchanged.

## Advanced frame-level training

Explicit frame-level labels can also be supplied:

    {
      "recordings": [
        {
          "id": "recording_01",
          "camera1": "camera1.h5",
          "camera2": "camera2.h5",
          "frame_labels": "labels.csv",
          "frames_analyzed": 10089,
          "expected_frames": [10090, 10090],
          "negative_weight": 1.0
        }
      ]
    }

Replace the example values with the actual recording
information.

The label CSV requires:

- frame1
- left_contact
- right_contact

Frame indices start at zero.

Contact labels must be contact or no_contact.

Negative sample weighting can be reduced for
additional highly correlated hard negative examples.

## Outputs

- touch_classifier_snapshot_6200.joblib
- training_summary.csv
- reviewed_frame_labels.csv
- training_metadata.json

To use the newly trained model, supply its path
with the --model argument of detect_contacts.py.

The original reference model remains unchanged.

## Original V4 training reproduction

The original V4 model was reconstructed using:

- Eight paired-camera recordings
- 23,157 supervised training frames
- Original feature definitions
- Original model hyperparameters
- Original sample weighting

All 1,200 decision-tree structures and stored
node values were reproduced identically.

Fitted imputation statistics and missing-value
indicator indices were also identical.

This reproduction used the original archived
frame-level labels.

See [retraining report](retraining_report.json).

## Review-based training test

The improved annotation conversion was tested
using synthetic annotation examples and one
completed historical review.

The improved conversion produced 3,484 training
frames compared with the original 3,506 frames.

Positive label counts remained unchanged for
both forepaws.

Both new classifiers were successfully fitted.

See [review training test](review_training_test.json).

## Limitations

Training reproducibility does not establish
generalization or scientific classification accuracy.

New models require independent validation.

Training and evaluation recordings must be kept
separate. Animal-level independence should also
be established where possible.

The original training dataset is retained in
an internal archive and is not distributed here.

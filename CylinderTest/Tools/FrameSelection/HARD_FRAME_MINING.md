# Forepaw Hard Frame Mining

This tool identifies potentially difficult forepaw predictions
for iterative DeepLabCut model refinement.

It analyzes existing DLC H5 prediction files without running
additional inference or modifying the original project.

## Selection criteria

Two types of candidates are identified:

- Uncertain: low prediction likelihood or missing coordinates.
- Jump: abrupt coordinate changes between consecutive frames.

Default settings:

- Likelihood threshold: 0.6
- Jump threshold: 25 pixels
- Frames per selection method: 10
- Preferred minimum interval: 0.5 seconds
- Snapshot: 6200

Both forepaws are considered.

Frames are selected according to candidate severity and temporal
spacing. Duplicate selections between the two methods are removed.

This is an adaptation of the original K-means-based workflow,
not an exact reproduction of its frame selection.

## Dataset separation

Provide a CSV manifest with the following columns:

    video_path,animal_id,recording_id,split

Allowed split values:

- train
- validation
- test

Only videos registered as training data may be used.

Training and held-out recordings must not share animal IDs
or recording IDs.

The script also checks for byte-identical copies of the input
video in the held-out split.

Correct and complete registration of animal identities and
recordings remains the user's responsibility.

## Usage

    python mine_forepaw_hardframes.py \
        --video training_video.mp4 \
        --h5 training_predictions.h5 \
        --split-manifest split_manifest.csv \
        --snapshot 6200 \
        --output hardframes \
        --confirm-inputs

Relative video paths in the manifest are resolved relative
to the manifest location.

## Output

- images/: original PNG frames
- hardframes.csv: frame indices and selection criteria
- report.json: extraction settings and source file hashes

Exported PNG pixels are verified against the decoded video frames.

## Manual annotation

The exported frames do not contain automatically accepted labels.

Assign the images to the appropriate DLC labeled-data folders,
manually annotate the required landmarks and inspect the
annotations using DeepLabCut check_labels.

Only reviewed annotations should be added to the training dataset.

## Technical verification

The tool was tested with synthetic predictions containing
known low-confidence observations and coordinate jumps.

The dataset separation checks successfully rejected four
types of prohibited input.

Candidate identification and frame decoding were additionally
tested on two real camera recordings containing 10,089
pose prediction rows each.

No real training images were exported during this test.

See hardframe_validation_report.json.

## Limitations

Low confidence does not necessarily indicate an incorrect
prediction. Occlusion and legitimate rapid movements may
also produce candidates.

The jump threshold depends on image resolution, frame rate
and recording geometry.

Video/H5 identity must be confirmed by the user.

Re-encoded copies and incorrectly registered animal identities
cannot reliably be detected by file hashes.

The tool does not automatically annotate images, create a
training dataset or start model training.

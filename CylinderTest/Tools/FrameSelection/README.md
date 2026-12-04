# Automatic Validation Frame Selection

This tool selects paired camera images for targeted DeepLabCut
landmark validation during potential cylinder wall contacts.

## Requirements

- Two corresponding camera recordings.
- DeepLabCut snapshot 6200 predictions in H5 format.
- RF V4 contact detection results.
- Python, pandas and OpenCV.

Use the environment described in ../../DLC-Network/INSTALLATION.md.

## Usage

    python select_validation_frames.py \
        --camera1-video camera1.mp4 \
        --camera2-video camera2.mp4 \
        --camera1-h5 camera1_predictions.h5 \
        --camera2-h5 camera2_predictions.h5 \
        --results rf_results \
        --pair-id recording001 \
        --output selected_frames \
        --confirm-pair

The user must confirm the correct assignment of videos and H5
files and the temporal alignment of the two recordings.

The script checks H5 hashes, frame counts, frame indices and
recorded frame rates. It does not independently establish
camera synchronization.

## Selection criteria

The selection prioritizes four evidence tiers:

1. Model contact, gated contact, direct ROI evidence and
   positive rearing proxy.
2. Model contact with direct ROI evidence.
3. Model contact with positive rearing proxy.
4. Other model contact candidates.

The original temporal selection algorithm is retained.

Different candidate contact segments and temporal distances
between selected frames are prioritized.

Default parameters:

- Frames per camera: 20
- Preferred minimum interval: 1 second
- Rearing score threshold: 0.18
- Random seed: 42

The preferred minimum interval may be reduced when necessary.

If insufficient contact candidates are available, fewer images
are exported. Negative frames are not added automatically.

## Output

- frames/camera1/
- frames/camera2/
- selected_frames.csv
- selection_report.json

Frames are decoded sequentially and saved as PNG images.
The saved image pixels are verified against the decoded frames.

The selected_frames.csv manifest can be passed directly to
../../DLC-Network/validation/prepare_validation.py.

## Technical verification

The original historical selection algorithm reproduced all
240 frame indices from six camera pairs.

The adapted RF V4 selection workflow was tested using one
camera pair. All 40 requested images were successfully exported.

The exported images were subsequently analyzed using
Subset9 snapshot 6200, producing 680 landmark observations.

See validation_report.json for the technical test summary.

## Limitations

The RF V4 selection policy is an adaptation of the original
historical selection procedure.

Selected images are model candidates, not manually confirmed
wall contacts.

This targeted sampling procedure is not a representative
random sample of the entire recording.

The tool does not modify original videos, H5 files, or models.

## Model refinement

See [Forepaw Hard Frame Mining](HARD_FRAME_MINING.md) for targeted selection of difficult training images.

# Visualization

Tools for visualizing DeepLabCut pose predictions from
paired CylinderTest camera recordings.

Neither tool requires retraining or rerunning DeepLabCut.

## Requirements

- Python environment described in ../../DLC-Network/INSTALLATION.md
- OpenCV
- NumPy
- pandas and PyTables
- Matplotlib
- Original camera recordings
- Corresponding DLC prediction HDF5 files
- A successful video quality control report

Generate the quality control report using
../QualityControl/check_videos.py.

Only use trusted HDF5 files.

## 1. Paired landmark video

The make_dlc_dot_video.py script creates a side-by-side
video of both camera views with filled circular markers.

### Usage

    python make_dlc_dot_video.py \
        --camera1 camera1.mp4 \
        --camera2 camera2.mp4 \
        --h5-camera1 camera1_predictions.h5 \
        --h5-camera2 camera2_predictions.h5 \
        --video-check video_check/video_check_report.json \
        --snapshot 6200 \
        --pcutoff 0.60 \
        --output landmark_video \
        --confirm-pair

### Optional parameters

- --start-s: start time in seconds
- --duration-s: output duration in seconds
- --radius: landmark marker radius in pixels
- --view-width: width of each camera panel
- --parts: selected landmark names

The default likelihood threshold is 0.60.
All available landmarks are displayed by default.

### Outputs

- landmarks_cam1_cam2.mp4
- visualization_report.json

## 2. Mouse stick diagram

The make_mouse_stick_diagram.py script produces
time-coloured two-dimensional posture sequences.

Landmark coordinates are normalized independently
for each camera using estimated cylinder geometry.

The processing includes likelihood filtering,
temporal median filtering, outlier rejection and
schematic skeleton construction.

### Usage

    python make_mouse_stick_diagram.py \
        --camera1 camera1.mp4 \
        --camera2 camera2.mp4 \
        --h5-camera1 camera1_predictions.h5 \
        --h5-camera2 camera2_predictions.h5 \
        --video-check video_check/video_check_report.json \
        --start-frame 840 \
        --end-frame 900 \
        --samples 7 \
        --camera both \
        --pcutoff 0.60 \
        --output stick_diagram \
        --confirm-pair

Frame intervals use zero-based indices and an
exclusive end frame.

Alternatively, manually reviewed touch events
can be selected using --review-csv and --review-id
instead of an explicit frame interval.

### Outputs

- stick_diagram.png (400 DPI)
- stick_diagram.pdf
- stick_diagram.svg
- sampled_points.csv
- stick_diagram_report.json

The CSV includes original pixel coordinates,
filtered pixel coordinates, normalized coordinates,
likelihoods and plotting decisions.

## Technical verification

The landmark video was tested using real
CylinderTest recordings and snapshot 6200.

The generated video contained 60 frames at
30 FPS with a resolution of 1800 x 506 pixels.

Coordinate scaling, landmark colours and
likelihood filtering were tested separately.

The stick diagram was tested using a selected
60-frame interval from the same recording pair.

See the accompanying validation reports.

## Scientific limitations

Both camera views are independent 2D projections.

The diagrams do not represent a 3D reconstruction.

Virtual shoulder and hip points are schematic
and were not independently tracked.

Filtered coordinates differ from the original
DLC predictions.

Selected frames favour sufficiently complete
postures and are not an unbiased sample.

Likelihood scores do not establish anatomical
localization accuracy.

Matching frame counts do not verify temporal
synchronization or camera/pose correspondence.

The user must confirm the correct input pairing.

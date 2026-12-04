# Quality Control

Tools for checking DeepLabCut training datasets and
recording inputs.

## Training dataset audit

The audit_training.py script provides a read-only
inspection of existing training iterations and
annotation folders.

### Usage

    python audit_training.py \
        --config /path/to/project/config.yaml \
        --output audit_results

### Output

- iteration_summary.csv
- iteration_frame_changes.csv
- annotation_folders.csv
- annotation_issues.csv
- audit_report.json

### Checks

- Number of annotated images per iteration
- Added and removed image references
- Changes to existing annotations
- Changes in landmark schemas
- Available standard and best checkpoints
- Missing image files
- Empty annotation rows
- References to incorrect annotation folders
- Images outside the selected training dataset
- Registration in video_sets

Missing video_sets registration does not necessarily
indicate an invalid training dataset.

### Technical verification

The tool was tested on five isolated training
iterations containing between 1,639 and 1,643 images.

All expected image counts, additions, removals and
checkpoint numbers were correctly identified.

See training_audit_report.json.

### Limitations

Iterations are compared in numerical order, which
does not necessarily represent training ancestry.

Annotation changes are compared using shared
label columns.

The script does not verify train/test assignments,
animal-level independence or model performance.

Checkpoint numbers are obtained from filenames,
not from checkpoint metadata.

The tool does not modify annotations, configurations
or trained models.

Only use trusted annotation HDF5 files.

## Paired camera video quality control

The check_videos.py script performs read-only technical
checks before pose estimation and contact detection.

### Usage

    python check_videos.py \
        --camera1 /path/to/camera1.mp4 \
        --camera2 /path/to/camera2.mp4 \
        --output video_check

Optional archive sources can be supplied using
--source1 and --source2.

### Checks

- File availability and SHA-256 checksums
- Video stream availability and resolution
- Full frame decoding using FFprobe
- First-frame readability using OpenCV
- Declared and decoded frame counts
- Camera frame count agreement
- Camera frame rate agreement
- Identical camera files
- Agreement with optional archive copies

### Metadata frame count tolerance

Strict frame count checks are enabled by default.

Some historical recordings contain a difference of one
frame between the declared and decoded frame counts.

For reviewed recordings, this difference can be accepted
using:

    --allow-one-frame-metadata-difference

The discrepancy remains documented as a warning.

This option does not allow different decoded frame counts
between cameras or ignore reported decoder errors.

### Outputs

- video_check_report.json
- FFprobe diagnostic logs
- OpenCV diagnostic logs

Exit code 0 indicates that the configured technical
checks passed.

Exit code 2 indicates detected video or camera-pair issues.

### Technical verification

The tool was tested on synthetic videos and a real
CylinderTest camera pair.

Both real videos contained 10,090 declared frames,
but FFprobe and a separate full OpenCV decoding test
identified 10,089 readable frames per camera.

The corresponding DeepLabCut prediction tables also
contained 10,089 rows.

Both videos had a resolution of 1920 x 1080 pixels
and a frame rate of 30 FPS.

Strict checking reported the metadata discrepancy.
Explicit metadata tolerance accepted the recordings
while retaining the warnings.

See video_check_validation_report.json.

### Limitations

Matching frame counts and frame rates do not establish
temporal synchronization.

The tool does not evaluate anatomical visibility,
motion blur, camera orientation or behavioral content.

The cause of the historical metadata discrepancy
was not established.

No video repair, trimming or re-encoding is performed.

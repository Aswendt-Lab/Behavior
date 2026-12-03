# How to detect forepaw contacts

## 1. Prepare the environment

Follow the installation instructions in the DLC-Network
directory.

The Random Forest inference requires numpy, pandas,
scikit-learn, joblib, PyTables and OpenCV.

The reference scikit-learn version is 1.7.2.

Only load trusted Joblib model files.

## 2. Generate DeepLabCut predictions

Analyze both synchronized camera recordings using the
Subset9 DeepLabCut model, Snapshot 6200.

Two unfiltered HDF5 prediction files are required.

Use continuous recordings, not individual selected
validation frames.

Both files must start at frame zero and contain
consecutive frame indices.

Verify camera synchronization before proceeding.
The program does not estimate temporal offsets.

## 3. Run contact detection

Navigate to the RF-ContactDetection directory.

The following command is an example. Replace the input
paths, recording name, frame rate and frame counts with
the actual values for your recording.

    python detect_contacts.py \
        --camera1 /path/to/camera1.h5 \
        --camera2 /path/to/camera2.h5 \
        --fps 30 \
        --video-name recording.mp4 \
        --expected-frames 10090 10090 \
        --output results_recording

The expected frame counts refer to the original videos,
not the number of HDF5 rows.

One missing terminal prediction frame is tolerated.
Both views are restricted to their common frame range.

The output directory must not already exist.

## 4. Review the results

### touch_frame_predictions.csv

Contains frame indices, timestamps, contact probabilities,
filtered probabilities and binary contact predictions.

The final spatially filtered predictions are stored in:

- predicted_left_rearing_gated
- predicted_right_rearing_gated
- predicted_both_rearing_gated

### contact_events.csv

Contains the aggregated contact intervals.

The start frame is inclusive and the end frame is exclusive.

A bilateral episode indicates that both forepaws were
predicted to participate within the aggregated interval.
This does not necessarily mean simultaneous contact.

### run_metadata.json

Contains analysis settings, input checksums, model
checksum and estimated cylinder geometry.

## 5. Quality control

Review the original videos and DeepLabCut predictions
alongside the detected contact intervals.

Pay particular attention to missing forepaw predictions,
incorrect left/right assignments, cylinder geometry and
potentially false bilateral contacts.

The distributed model does not retain training recording
identifiers. Independence between training and validation
recordings must therefore be established separately.

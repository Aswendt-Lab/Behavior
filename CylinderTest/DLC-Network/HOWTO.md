# How to analyze cylinder test videos

## 1. Install DeepLabCut

Follow the instructions in [INSTALLATION.md](INSTALLATION.md).

The workflow requires a DeepLabCut 3 environment with
the PyTorch engine.

## 2. Prepare the model

Navigate to the Subset9 directory:

    cd Subset9

Prepare a local DeepLabCut project:

    python prepare_model.py ~/CylinderTest-project

The destination directory must not already exist.

The preparation script copies the model configuration,
training metadata and checkpoint into a new project.
It verifies the checkpoint checksum and adjusts the
project paths automatically.

## 3. Prepare the videos

Copy the recordings to a suitable working directory.

The model was developed for mouse cylinder test recordings
obtained using the original laboratory setup.

For recordings from multiple cameras, each camera view
is analyzed separately with DeepLabCut.

Retain the original recordings and their frame rates.

## 4. Analyze videos

Start Python in the activated DeepLabCut environment:

    python

Run the following commands, adapting the video path:

    from pathlib import Path
    import deeplabcut

    config = str(
        Path.home() / "CylinderTest-project/config.yaml"
    )

    video = "/path/to/recording.mp4"

    deeplabcut.analyze_videos(
        config,
        [video],
        shuffle=1,
        trainingsetindex=0,
        save_as_csv=True
    )

DeepLabCut automatically selects Snapshot 6200 from
training iteration 16 in the prepared project.

## 5. Generate a labeled video

After video analysis, run:

    deeplabcut.create_labeled_video(
        config,
        [video],
        shuffle=1,
        trainingsetindex=0,
        draw_skeleton=False
    )

The default likelihood threshold in the supplied
project configuration is 0.6.

For visual inspection, the likelihood threshold
can be adjusted using the pcutoff setting in config.yaml.

## 6. Review the output

DeepLabCut generates prediction files containing
the following values for each landmark and frame:

- X-coordinate
- Y-coordinate
- Likelihood

The HDF5 file contains the structured prediction data.
The CSV file provides an alternative tabular format.

Coordinates are expressed in image pixels.

The likelihood value is a model confidence score,
not a directly validated probability of correct
landmark localization.

## 7. Quality control

Inspect the labeled videos before using the predictions
for downstream analysis.

Pay particular attention to:

- Left and right forepaw localization
- Missing predictions
- Abrupt changes in predicted coordinates
- Occluded anatomical keypoints
- Cylinder reference landmarks
- Incorrect left/right assignments

A lower likelihood threshold may display additional
predictions, but does not necessarily improve accuracy.

## 8. Downstream analysis

The DeepLabCut output provides the basis for
feature extraction and Random Forest-based forepaw
contact detection.

See the [Kinematics directory](../Kinematics/README.md).

Pose estimation alone does not distinguish stable
forepaw contacts from paw drags.

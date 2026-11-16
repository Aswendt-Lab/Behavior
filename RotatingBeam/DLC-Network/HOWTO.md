# How to analyze Rotating Beam videos with DeepLabCut

[Network and validation](README.md) · [DLC project](RotatingBeam3.1/README.md) · [Repository overview](../../README.md)

Use the trained network to export body-part coordinates and create labeled videos for quality control. This procedure assumes a working TensorFlow-based DeepLabCut 2.x environment. The SOP illustrations show DLC 2.2.3; tab names may vary between versions.

For the adapted ARM/NVIDIA model, use the [GPU project and DLC launcher](RotatingBeam3.1-GPU/README.md#open-in-deeplabcut). It opens the current **shuffle-9 / 150000** project with its custom PyTorch graph registered. The original TensorFlow instructions below retain shuffle 7 / 175000. Prepare videos as in step 1. The project-loading screenshots below describe the original TensorFlow workflow; the adapted project has its own `config.yaml` and PyTorch engine.

## 1. Prepare the videos

Keep the original recordings and save prepared videos in a separate analysis directory with enough space for predictions and labeled video copies. Use stable filenames that identify the animal, session, and trial.

For cropping, use [Aswendt-Lab Tools: CropVideo4DLC](https://github.com/Aswendt-Lab/Tools/tree/main/CropVideo4DLC) and its [usage instructions](https://github.com/Aswendt-Lab/Tools/blob/main/CropVideo4DLC/Readme.md).

1. Open `CropVideo_SetFramrate_GUI_multiple.py` in its working environment and select the input MP4 files.
2. Press Enter at the FPS prompt to preserve each video's original frame rate.
3. Select the crop rectangle in the first video. Include the mouse's complete movement area and all four beam landmarks used for geometric calculations. Check representative frames, including paw slips.
4. Use a batch with the same camera position and image dimensions: the tool applies the first video's crop rectangle to every selected video. Process different setups separately.
5. Answer `no` to the mirror prompt unless the recording needs a deliberate orientation correction. In this tool, `yes` rotates the image by 180 degrees through horizontal and vertical flips.
6. Select an existing output directory. The output filenames include the FPS and `_crop`.
7. Check the resulting videos for crop boundaries, orientation, playback speed, and complete traversal coverage before running DLC.

The tool writes every input frame with the selected output FPS; changing the FPS changes playback timing rather than resampling frames. Preserve the original FPS for speed and event-time calculations. DLC coordinates will refer to the cropped image, so record the output dimensions and crop position with the analysis.

Use these prepared files for both analysis and labeled-video creation. The local project's `cropping` setting is `false`; keep dynamic cropping disabled in the steps below.

## 2. Open the existing project

Start the GUI from an already configured DLC environment:

```bash
python -m deeplabcut
```

1. Open **Manage Projects** (or **Manage Project**).
2. Choose **Load existing project**.
3. Click **Browse** and select this checkout's [`RotatingBeam3.1/config.yaml`](RotatingBeam3.1/config.yaml).
4. Click **OK** to load it, then acknowledge **Project loaded!**.
5. Check that `project_path` in the configuration points to the local `RotatingBeam3.1` directory. If it still contains `.` or another location, set it to the absolute path of that directory; the [Python quick start](RotatingBeam3.1/README.md#use-the-original-project) also sets it.

Keep `config.yaml` together with its `dlc-models` directory. The project already contains the trained checkpoint: frame extraction, labeling, training-dataset creation, and training are unnecessary for video inference.

<img src="sop-images/load-project.png" alt="DeepLabCut Manage Project tab showing Load existing project and the Project loaded confirmation" width="900">

*Load an existing project. Use the local configuration above in place of the historical server path shown in the SOP.*

## 3. Select videos and analysis settings

Open **Analyze videos**. Enlarge the window if the tab or its controls are hidden. Click **Select videos to analyze**, then select one or more prepared videos with the same file extension.

| Setting | Value for this repository |
| --- | --- |
| Configuration | `RotatingBeam3.1/config.yaml` |
| Shuffle | **7** |
| Training fraction, if shown | **0.95** (training-set index 0) |
| Snapshot | **175,000 iterations** (`snapshotindex: -1`; the only included checkpoint) |
| Videotype | Match the selected files, usually `.mp4` |
| Save results as CSV | **Yes** |
| Save results as NWB | **No** |
| Filter predictions | **No** |
| Dynamically crop bodyparts | **No** |
| Let plots pop up | **No** |
| Plot trajectories | **No** |

<img src="sop-images/analyze-videos.png" alt="DeepLabCut Analyze videos tab with CSV export enabled and filtering, dynamic cropping, and plotting disabled" width="900">

*The SOP screenshot shows shuffle 9 for a later refined project. Enter **7** for the checkpoint included here. Shuffle 9 is not included in this repository.*

Click **Analyze Videos**. Leave the terminal and GUI running until the batch finishes. Watch the terminal for progress and errors; a selected GUI button alone does not indicate successful completion.

<img src="sop-images/analysis-progress.png" alt="Terminal showing the input video, frame rate, frame count, and inference progress" width="850">

*The terminal reports the video being processed, frame dimensions, FPS, and progress. These are example values from the SOP.*

If the run fails, check the last error, configuration path, shuffle, checkpoint files, and selected video paths before restarting. For a new batch, the SOP recommends closing and reopening the GUI, then loading the project again.

## 4. Check the prediction files

By default, predictions are written beside each input video. For every analyzed video, expect:

| File | Content and use |
| --- | --- |
| `*DLC*.csv` | Frame-wise coordinates and likelihoods for downstream R analysis |
| `*DLC*.h5` | Native tabular predictions used by DLC, including labeled-video creation |
| `*DLC*.pickle` | Analysis metadata; retain with the predictions for provenance |

Check that every selected input has outputs. Confirm the scorer identifies **shuffle 7** and **175000**, that frame rows cover the video, and that the body-part names match the [19 configured landmarks](README.md#annotated-landmarks).

The CSV has three header rows (`scorer`, `bodyparts`, `coords`), followed by one row per frame. Each landmark has `x`, `y`, and `likelihood` columns; the first column is the frame index. Coordinates are in image pixels. Convert frame indices to seconds using the analyzed video's FPS.

<img src="sop-images/csv-output.png" alt="DLC CSV with scorer, bodyparts, and coords headers followed by frame-wise values" width="1000">

*Example CSV structure from the SOP. Its scorer names a different model (shuffle 9, 150,000 iterations); outputs from this repository should identify shuffle 7 and 175,000 iterations.*

If a spreadsheet displays the entire CSV row in one cell, import it with comma separation and a decimal point. Preserve the original CSV for analysis; spreadsheet locale conversion can change numeric values.

Retain the HDF5 and metadata files through quality control. CSV is sufficient for the historical R import, but deleting the native outputs early can prevent labeled-video creation without rerunning inference.

## 5. Create labeled videos for quality control

Once analysis has completed, open **Create videos** and select the same prepared input videos. Ensure enough disk space for the additional video files.

| Setting | Value |
| --- | --- |
| Videotype | Match the analyzed files |
| Shuffle | **7** |
| Include skeleton | **No** |
| Number of trail points | **0** |
| Higher-quality video | **No** |
| Use filtered predictions | **No** |
| Plot all bodyparts | **Yes** |

Click **RUN** (or the labeled-video creation button in your GUI version).

<img src="sop-images/create-videos.png" alt="Create videos tab showing body-part labels enabled, no skeleton, zero trail points, and unfiltered predictions" width="900">

*Use shuffle **7**, replacing the screenshot's shuffle 9. Keep the remaining options as listed above.*

A labeled frame without skeleton or trailing points looks like this:

![Mouse on the rotating beam with body-part points overlaid](sop-images/labeled-frame.png)

*Example overlay from the SOP.*

Inspect the start and end of the traversal, paw slips, and periods with occlusion. Check that landmarks follow the correct body parts, the paws remain correctly identified near and below the beam, and beam landmarks remain stable. Review representative videos before processing a large batch. Record tracking failures alongside the analysis results.

Skeletons and trails are optional visual aids. With this project's dense skeleton definition they can obscure individual landmarks, so leave them off for the first inspection:

| Skeleton enabled | Trailing points enabled |
| --- | --- |
| ![Dense white skeleton connections over the mouse](sop-images/skeleton-frame.png) | ![Colored trails behind tracked landmarks](sop-images/trailing-points-frame.png) |

*Optional overlay examples from the SOP.*

## 6. Prepare the R analysis handoff

Keep the CSV outputs together with the analyzed video filenames, FPS, cropped dimensions, crop coordinates, orientation changes, and model identity (shuffle 7, checkpoint 175,000). The [Kinematics](../Kinematics/README.md) folder links to the original R analysis.

The historical R workflow excludes predictions with likelihood below **0.9**. This differs from the configuration's plotting cutoff, `pcutoff: 0.6`; visualization alone does not establish that a point meets the R inclusion threshold. Preserve the raw likelihood values in the exported CSV.

## Sources

GUI procedure and illustrations: lab document *SOP DeepLabCut Rotating Beam*, steps 7-11, printed pp. 3-7. [Image provenance](sop-images/README.md).

Cropping: [Aswendt-Lab Tools, CropVideo4DLC](https://github.com/Aswendt-Lab/Tools/tree/main/CropVideo4DLC), including its usage instructions and `CropVideo_SetFramrate_GUI_multiple.py`.

Network identity and validation: [Rotating Beam DLC network](README.md), including the original thesis and GIN dataset references.

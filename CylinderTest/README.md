# Cylinder Test

**Markerless pose estimation and automated forepaw contact detection**

![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)
![DeepLabCut 3](https://img.shields.io/badge/DeepLabCut-3-orange)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)
![Random Forest](https://img.shields.io/badge/Classifier-Random%20Forest-green)

## Overview

The cylinder test is a behavioral assessment used to investigate forelimb motor impairment in rodents. This project combines DeepLabCut-based markerless pose estimation with Random Forest-based forepaw contact detection to support the analysis of mouse cylinder test recordings following experimental stroke.

The workflow was developed within the Aswendt Lab at University Hospital Frankfurt as part of the bachelor's thesis *Markerless pose estimation for automated analysis of the cylinder test*.

## Analysis workflow

```mermaid
flowchart TD
    A[Dual-camera recordings] --> B[Video quality control]
    B --> C[DeepLabCut pose estimation]
    C --> D[Spatial and temporal feature extraction]
    D --> E[Random Forest contact detection]
    E --> F[Contact event aggregation]
    F --> G[Manual review and behavioral analysis]
```

## Pose estimation

The DeepLabCut model predicts 17 landmarks from each camera recording: nine anatomical landmarks and eight cylinder reference landmarks. The predictions contain two-dimensional pixel coordinates and likelihood scores.

### Landmark detection example

![Paired camera views with predicted landmarks](assets/landmark_detection.png)

[View example tracking video](assets/example_tracking.mp4)

*DeepLabCut predictions from two camera perspectives using snapshot 6200 and a likelihood threshold of 0.60.*

### Two-dimensional posture visualization

![Filtered mouse posture sequences](assets/mouse_posture.png)

*Example of a filtered posture sequence from two camera perspectives. Dashed limb links are schematic. Each view is normalized independently and does not represent a three-dimensional reconstruction.*

## Available models

| Model | Architecture | Reference |
| --- | --- | --- |
| [Subset9](DLC-Network/Subset9/) | ResNet-50, bottom-up pose estimation | Iteration 16, snapshot 6200 |
| [Forepaw contact detection](Kinematics/RF-ContactDetection/) | Random Forest | Version 4 |

The Random Forest workflow uses spatial and temporal features derived from both camera perspectives. Separate classifiers predict left and right forepaw wall contacts, which are subsequently aggregated into contact episodes.

## Getting started

1. [Install the required software](DLC-Network/INSTALLATION.md).
2. [Check the camera recordings](Tools/QualityControl/).
3. [Prepare the DLC model and analyze videos](DLC-Network/HOWTO.md).
4. [Detect forepaw contacts](Kinematics/RF-ContactDetection/HOWTO.md).
5. [Review the detected events](Kinematics/RF-ContactDetection/review/).
6. [Visualize the predictions](Tools/Visualization/).

## Repository structure

| Directory | Description |
| --- | --- |
| [Benchmark](Benchmark/) | Frozen reference results and comparisons for new models |
| [DLC-Network](DLC-Network/) | Pose estimation model, installation, methods and validation |
| [Kinematics](Kinematics/) | Feature extraction, contact detection and review |
| [Tools](Tools/) | Supporting analysis and model refinement tools |

### Supporting tools

| Tool | Purpose |
| --- | --- |
| [FrameSelection](Tools/FrameSelection/) | Validation frame selection and difficult-frame mining |
| [TrainingUtilities](Tools/TrainingUtilities/) | Training dataset preparation, continuation and fine-tuning |
| [QualityControl](Tools/QualityControl/) | Video and training dataset checks |
| [Visualization](Tools/Visualization/) | Landmark videos and 2D posture diagrams |

## Comparing a new model

Use the [historical benchmark](Benchmark/README.md) to compare saved predictions with Subset9 snapshot 6200 and Random Forest V4. The benchmark checks the input cohort and uses the original scoring code.

| Historical endpoint | Reference result |
| --- | ---: |
| Forepaw coverage on 240 images | 321/480 (66.88%) |
| Combined localization, two-rater mean | 76.81% |
| Contact markers matched across 58 recordings | 794/865 (91.79%) |
| Correct paw class among matched markers | 657/794 (82.75%) |

Coverage measures how often the model displays a point. Accuracy requires two independent reviews of the new predictions. The archived event replay assumes aligned cameras. Acquisition offsets remain unverified, so new paired comparisons require timing evidence. Neither cohort is certified as an independent holdout.

Run the public checks from this directory with `python3 -m unittest discover -s Benchmark/tests`. The [reference results](Benchmark/reference_results.json) are public. Individual ratings and source recordings remain private.

## Validation

The workflow includes separate procedures for evaluating pose estimation and automated contact detection.

- [Pose estimation validation](DLC-Network/validation/)
- [Contact detection validation](Kinematics/RF-ContactDetection/validation/)
- [Technical checkpoint verification](DLC-Network/VALIDATION.md)

Individual components were technically tested in the original laboratory environment. A fresh installation and a complete end-to-end rerun from raw recordings have not been verified.

## Current limitations

- The workflow is intended to support manual cylinder test assessment rather than replace it entirely.
- Reliable side-specific contact classification remains challenging.
- The Random Forest classifiers detect wall contacts but do not distinguish stable touches from paw drags.
- Correct camera pairing and temporal synchronization must be established separately.
- The workflow does not provide calibrated three-dimensional reconstruction.
- The example visualizations are illustrative and do not establish localization accuracy or contact detection performance.

## Further development

Tools for additional annotations, model refinement, training continuation and evaluation are provided. The original training datasets and full training checkpoints are retained separately. Contact the laboratory regarding access.

## References and related resources

- [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut)
- [DeepLabCut documentation](https://deeplabcut.github.io/DeepLabCut/)
- [Aswendt Lab Behavior repository](../README.md)

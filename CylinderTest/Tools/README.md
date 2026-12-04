# CylinderTest Tools

Supporting tools for DeepLabCut-based pose estimation,
model refinement, quality control and visualization.

## Available tools

| Directory | Purpose |
| --- | --- |
| [FrameSelection](FrameSelection/) | Validation frame selection and difficult-frame mining |
| [TrainingUtilities](TrainingUtilities/) | Dataset preparation, training continuation and fine-tuning |
| [QualityControl](QualityControl/) | Training dataset audits and paired video checks |
| [Visualization](Visualization/) | Landmark videos and scientific 2D posture diagrams |

## Recommended workflow

1. Check the original camera recordings.
2. Analyze the recordings using the DLC model.
3. Inspect the predicted landmarks.
4. Identify difficult frames if refinement is required.
5. Manually annotate and review additional training images.
6. Prepare a new training iteration.
7. Resume training or fine-tune the model.
8. Evaluate the updated model independently.
9. Revalidate downstream contact detection.

## Related components

- [DeepLabCut model and pose validation](../DLC-Network/)
- [Random Forest contact detection](../Kinematics/)

The individual directories contain detailed usage
instructions, technical validation reports and
file checksums.

The scientific reference model is Subset9,
iteration 16, snapshot 6200.

Newly trained models must be independently evaluated
before replacing the reference model.

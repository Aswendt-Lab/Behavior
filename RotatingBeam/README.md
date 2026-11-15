# Rotating Beam

[Repository overview](../README.md)

DeepLabCut pose estimation and R-based analysis of mouse traversal timing, speed, hind-limb drops, and gait kinematics.

| Folder | Purpose |
| --- | --- |
| [DLC-Network](DLC-Network/README.md) | DLC inference project, network provenance, training, and validation |
| [Tools](Tools/README.md) | Supporting utilities for this assay |
| [Kinematics](Kinematics/README.md) | Behavioral and kinematic analysis pipelines |

See the [illustrated video-analysis how-to](DLC-Network/HOWTO.md) for cropping, DLC inference, CSV export, and labeled-video quality control.

For Apple GPU inference, use the [bundled RotatingBeam3.1 GPU model](DLC-Network/RotatingBeam3.1-GPU/README.md) and its command-line instructions. It preserves the original trained weights without retraining; CUDA validation is pending.

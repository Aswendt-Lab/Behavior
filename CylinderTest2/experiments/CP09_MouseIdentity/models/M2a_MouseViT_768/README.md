# M2a forepaw tracking model

[Project overview](../../../../README.md) · [Experiment history](../../../../docs/EXPERIMENT_HISTORY.md) · [Results](../../../../docs/results/README.md)

M2a predicts nine anatomical landmarks and eight cylinder reference points from a single camera frame. It retains the original CylinderTest landmark names for downstream comparison. Its confidence scores require separate calibration before use with the original contact classifier.

## Training record

The archived [configuration](config.template.yaml) and [training status](train_status.json) identify the following settings.

| Setting | Value |
|---|---|
| Software | Lightning Pose 2.5.0 |
| Network | DINOv3 ViT-B (`vitb_dinov3`), nonlinear CNN heatmap head, MSE loss |
| Initialization | MightyMouse base backbone, `mightymouse_base_backbone.safetensors` |
| Resize and augmentation | 768 × 768, DLC augmentation, horizontal flips disabled |
| Split | 1,328 training images and 147 validation images |
| Optimization | Adam, initial learning rate 0.00005, batch size 4, unfreeze at step 1,500 |
| Seeds | 42 for data and model |
| Completed steps | 30,000 with validation every 500 steps |
| Selected checkpoint | `epoch=61-step=20500-best.ckpt` (1,033,567,291 bytes) |

The training configuration records a video threshold of 0.9. The final CP15 comparison used 0.5. These settings serve different stages.

## Locating the model

The private archive root on the import workstation is `CylinderTest2/local_only/shared`. Within that root, the model directory is `experiments/CP09_MouseIdentity/models/M2a_MouseViT_768`. It includes the original configuration, predictions, annotation table and selected checkpoint under `tb_logs/M2a_MouseViT_768/version_0/checkpoints/`. See the [artifact checksums](../../../../docs/results/checkpoints.sha256).

The template preserves the training parameters with four server paths replaced. For a relocated working copy, replace `<ARCHIVE>` with the experiment archive root, `<DLC_ROOT>` with the original Subset9 project and `<MODEL>` with the full model directory. Provide the empty video directory specified in the template. Preserve the archived configuration and original weights. The [validation set](../../../../validation/README.md) includes all 147 development images. Training images and the complete training environment remain separate.

## Interpretation

[CP15](../../../../README.md#final-model-comparison-cp15) used the same validation images during development. M2a was retained for its landmark coverage and observed performance during wall contact. Pose accuracy alone cannot establish contact timing, simultaneous contacts or dragging. Those questions remain in the [CP16 plan](../../../../docs/CP16_PLAN.md).

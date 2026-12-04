# DeepLabCut Training Utilities

These tools support the iterative refinement of the
CylinderTest single-animal PyTorch pose-estimation model.

The original Subset9 model contains 17 landmarks and uses
a ResNet-50 backbone with a bottom-up pose-estimation head.

## Requirements

- A compatible DeepLabCut PyTorch project.
- Existing annotated images and training dataset.
- A compatible source checkpoint and model configuration.
- NVIDIA GPU with sufficient available memory.
- DeepLabCut 3.0.0rc13 or rc14.

See ../../DLC-Network/INSTALLATION.md.

The workflow was tested using the internal Subset9
training archive and DeepLabCut 3.0.0rc13.

The public inference checkpoint does not contain the
original training images or annotations.

## 1. Prepare additional annotations

Use the frame selection tools in ../FrameSelection/
to identify difficult training images.

Manually annotate the images using DeepLabCut and
inspect the annotations using check_labels.

Only reviewed annotations should be used.

Keep independent validation animals and recordings
separate from the training dataset.

## 2. Create a new training iteration

    python prepare_training.py \
        --config /path/to/project/config.yaml \
        --new-labels /path/to/project/labeled-data/new_video/CollectedData_scorer.h5 \
        --iteration 17 \
        --confirm-reviewed-training

The --new-labels argument can be repeated to include
multiple annotation files.

Omit --new-labels to create another training iteration
without adding images.

The script preserves the existing training and test
assignments. Additional images are assigned exclusively
to the training split.

The original configuration and model iteration are retained.

A new configuration file, training dataset and model
configuration are generated.

Use an unused iteration number.

## 3. Resume training

A full checkpoint containing model weights, optimizer
state and scheduler state is required.

    python train_model.py \
        --config /path/to/project/config.iteration17.yaml \
        --checkpoint /path/to/full/snapshot-6200.pt \
        --source-model-config /path/to/source/pytorch_config.yaml \
        --mode resume \
        --epochs 100 \
        --batch 32 \
        --confirm-training

The number of epochs specifies additional training epochs.

The original optimizer and scheduler settings are retained.

## 4. Fine-tune the compact model

The compact Subset9 checkpoint contains the model weights
but does not contain optimizer or scheduler states.

    python train_model.py \
        --config /path/to/project/config.iteration17.yaml \
        --checkpoint /path/to/compact/snapshot-6200.pt \
        --source-model-config /path/to/source/pytorch_config.yaml \
        --mode finetune \
        --epochs 100 \
        --batch 32 \
        --lr 0.00001 \
        --confirm-training

Fine-tuning starts a new epoch count and initializes a
new optimizer.

The learning rate is constant in this implementation.

The example learning rate is not an optimized recommendation.

Use separate target iterations for different training runs.

## 5. Training outputs

The training folder contains:

- pytorch_config.yaml
- snapshot checkpoints
- learning_stats.csv
- train.txt
- training_report.json

The training report records checkpoint hashes, epoch
numbers, dataset sizes, optimizer steps and available
evaluation metrics.

The preparation report is stored in the corresponding
training dataset directory.

## 6. Technical verification

The original training archive contained:

- 1,639 annotated images
- 1,475 training images
- 164 test images
- 17 landmarks

Full checkpoint continuation was verified from epoch
6200 to epoch 6201.

The optimizer advanced from 94,000 to 94,047 steps.
The scheduler advanced by one epoch.

Fine-tuning from the compact checkpoint was verified
using a newly initialized optimizer.

Both newly trained models successfully analyzed a
20-frame test recording.

Dataset expansion was tested using four explicitly
marked artificial training images.

The final portable training program was tested in
both resume and fine-tuning modes.

See validation_report.json for the detailed results.

## 7. Limitations

These tests establish technical functionality, not
scientific improvement.

The artificial test images and resulting checkpoints
must not be used as scientific training data or released
as improved models.

The historical DLC split is image-based and does not
establish animal-level independence.

The duplicate-image check detects identical file contents,
not all visually equivalent or modified images.

Dataset preparation assumes an existing compatible
DLC training dataset.

A completely new external training project was not tested.

The training program uses a fixed batch size and does
not automatically retry after GPU memory errors.

Use only one training or dataset preparation process
per project at a time.

The RF V4 classifier was developed for snapshot 6200.
A newly trained pose model requires renewed evaluation
of the downstream contact detection workflow.

The original snapshot 6200 remains the scientific
reference model.

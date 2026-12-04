# Installation

## Requirements

- Conda or Miniforge
- Python 3.10
- DeepLabCut 3 with PyTorch
- NVIDIA GPU recommended for inference and training

## Validated environment

The model was tested on a Linux workstation with an
NVIDIA RTX 6000 Ada Generation GPU.

| Component | Version |
|---|---|
| Python | 3.10.20 |
| DeepLabCut package | 3.0.0rc14 |
| DeepLabCut reported version | 3.0.0rc13 |
| PyTorch | 2.11.0+cu130 |
| Torchvision | 0.26.0 |
| PyTorch CUDA | 13.0 |
| NVIDIA driver | 595.99.02 |

## Installation in a new environment

The following commands are a proposed installation
procedure based on the validated reference environment.

Create the environment:

    conda env create -f environment.yml
    conda activate cylinder-dlc

For an NVIDIA GPU compatible with CUDA 13.0:

    python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130

Install DeepLabCut and the reference dependencies:

    python -m pip install -r requirements-reference.txt
    python -m pip check

Verify the installation:

    python -c "import deeplabcut; print(deeplabcut.__version__)"
    python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

## Existing laboratory environment

On the original laboratory workstation, the model was
tested using the existing dlc3 Conda environment:

    conda activate dlc3

## Other hardware

Select a compatible PyTorch distribution for the
available operating system and hardware.

Inference on CPU, Apple MPS and other GPU configurations
has not been verified for this model.

## Documentation

- https://deeplabcut.github.io/DeepLabCut/docs/installation.html
- https://pytorch.org/get-started/previous-versions/

## Validation status

The original laboratory environment was successfully
used for model inference and checkpoint verification.

A fresh installation using the proposed environment
files has not yet been tested.

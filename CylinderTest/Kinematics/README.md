# Kinematics and behavioral analysis

This directory contains downstream analysis methods
for DeepLabCut-based cylinder test recordings.

## Available workflow

| Resource | Description |
|---|---|
| [RF-ContactDetection](RF-ContactDetection/README.md) | Random Forest-based forepaw wall contact detection |

The workflow combines pose predictions from two
synchronized camera perspectives.

It produces frame-level contact predictions and
aggregated left, right and bilateral contact episodes.

## Limitations

The current workflow does not provide calibrated
three-dimensional reconstruction or reliable separation
of stable touches and paw drags.

Detected contacts require further quality control
before quantitative behavioral interpretation.

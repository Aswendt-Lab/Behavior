# Technical model validation

## Objective

The technical validation was performed to verify that
the preparation of a portable DeepLabCut project and
the removal of training-specific checkpoint components
did not alter the trained model parameters.

## Checkpoint preparation

The optimizer and scheduler states were removed from
the original Snapshot 6200 checkpoint.

All 163 tensors of the model state were verified to
be exactly identical after checkpoint conversion.

| Checkpoint | Size |
|---|---:|
| Original checkpoint | 279.99 MiB |
| Compact checkpoint | 93.33 MiB |
| Size reduction | 66.67% |

## Software and hardware environment

- Python: 3.10.20
- DeepLabCut package version: 3.0.0rc14
- DeepLabCut reported import version: 3.0.0rc13
- PyTorch: 2.11.0+cu130
- PyTorch CUDA version: 13.0
- GPU: NVIDIA RTX 6000 Ada Generation
- NVIDIA driver: 595.99.02
- Inference batch size: 8

## Full versus compact checkpoint

Independent local DeepLabCut projects were prepared
for inference using the full and compact checkpoints.

Both models were applied to 16 videos containing
20 selected frames each.

The resulting HDF5 files were compared with respect
to frame indices, landmark order, predicted coordinates,
likelihood values and missing values.

| Metric | Result |
|---|---:|
| Videos | 16 |
| Frames | 320 |
| Landmark predictions | 5440 |
| Output values | 16320 |
| Exactly identical outputs | 16320/16320 |
| Maximum x-coordinate difference | 0 px |
| Maximum y-coordinate difference | 0 px |
| Maximum likelihood difference | 0 |
| Changed threshold decisions at 0.5 | 0 |
| Changed threshold decisions at 0.6 | 0 |
| Identical NaN positions | Yes |

All predicted coordinate and likelihood values were
identical under the tested conditions.

## Comparison with historical predictions

The predictions obtained from the compact checkpoint
were additionally compared with the archived predictions
from the same 16 videos.

| Metric | Mean absolute difference | Maximum absolute difference |
|---|---:|---:|
| X-coordinate | 0.112131 px | 575.834900 px |
| Y-coordinate | 0.004056 px | 2.834412 px |
| Likelihood | 0.000155 | 0.001279 |

Two landmark predictions showed Euclidean coordinate
differences greater than 5 pixels. Both had likelihood
values below 0.05 in both sets of predictions.

The largest coordinate difference concerned the
cyl_top_right landmark, with a likelihood of approximately
0.021.

Among predictions exceeding the likelihood threshold
in both analyses, the maximum Euclidean coordinate
difference was 2.619 pixels at thresholds of 0.5 and 0.6.

One prediction crossed the likelihood threshold of 0.5,
changing from 0.500048 to 0.499931.

No threshold decisions changed at 0.6.

The origin of the historical numerical differences
was not established. However, the identical predictions
obtained from the full and compact checkpoints indicate
that these differences were not attributable to checkpoint
conversion under the tested conditions.

## Conclusion

Removing the optimizer and scheduler states reduced the
checkpoint size without altering the model tensors or
the inference outputs on the tested dataset.

The compact checkpoint therefore provides a suitable
alternative to the original checkpoint for inference
under the tested conditions.

## Scope and limitations

This technical verification is separate from the
scientific assessment of pose-estimation accuracy
performed in the bachelor's thesis.

It does not establish localization accuracy against
independent manual annotations.

Inference on other operating systems, hardware platforms
and software versions has not been verified.

## Supporting files

- [Model provenance](Subset9/SOURCES.json)
- [Machine-readable validation report](Subset9/validation_report.json)
- [Checkpoint checksum](Subset9/SHA256SUMS)

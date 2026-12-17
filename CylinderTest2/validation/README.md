# CP15 pose validation set

[Project overview](../README.md) · [Per-paw results](../docs/results/final_pose_metrics_pcutoff05.csv) · [Verification script](../tools/verify_cp15.py)

This package contains the same 147 images used to compare M2a, M4b, M4d and M4c. The split was used during development and model selection. It cannot provide an independent estimate of performance on new animals.

## Files

| File | Contents |
|---|---|
| [Images](images/) and [SHA-256 checksums](images.sha256) | 147 original unmarked PNGs, including 145 at 1920 × 1080 and two at 602 × 832 |
| [Manual annotations](annotations.csv) | Original 17-landmark coordinates, including 137 left and 135 right forepaw annotations |
| [M2a](predictions/M2a.csv) and [M4c](predictions/M4c.csv) | Nine anatomical landmarks and eight cylinder reference points |
| [M4b](predictions/M4b.csv) | Two forepaws |
| [M4d](predictions/M4d.csv) | Nine anatomical landmarks |

Every CSV contains three header rows (scorer, body part and coordinate) followed by 147 data rows. Join tables by the first column, a relative path such as `images/cp15_001.png`. Neutral IDs replace recording paths, and the annotation scorer is labeled `manual`. IDs follow SHA-256 order and carry no timing or animal information.

Coordinates are in image pixels. Empty annotation cells indicate missing labels. Predictions include x, y and likelihood for each landmark, plus a final split column. The original annotation table contains known left/right errors. Later CP14 review edits were excluded to preserve the published comparison.

## Reproduce the comparison

From the repository root, run the following with Python 3.9 or later.

```bash
python3 CylinderTest2/tools/verify_cp15.py
```

The verifier checks image integrity and row alignment, then compares recomputed values to all eight model and paw rows. Predictions with likelihood ≥0.5 and finite coordinates count as detections. RMSE uses detected positions with manual labels. Coverage and accuracy within 25 pixels use all annotated positions. No GPU or network weights are required.

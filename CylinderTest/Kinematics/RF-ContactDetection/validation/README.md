# Scientific validation of forepaw contact detection

This workflow compares manually annotated contact
timestamps with automatically detected RF contact episodes.

## Required inputs

The manual annotation CSV requires:

| Column | Description |
|---|---|
| video_id | Unique recording identifier |
| sheet | Dataset or batch name |
| annotation_id | Unique annotation identifier |
| excel_row | Annotation ordering index |
| time_sec | Timestamp in seconds |
| touch_label | left, right, both or empty |
| drag_label | left, right, both or empty |
| annotation_status | Annotation completion status |

Create a validation_manifest.json file:

    {
      "recordings": [
        {
          "video_id": "recording_01",
          "run_dir": "/path/to/rf_results_01"
        }
      ]
    }

Recording identifiers must correspond to those in
the annotation CSV.

All recordings must use the same RF model.
Training and development recordings must be excluded.

## Run validation

    python validation/validate_contacts.py \
        --manifest validation_manifest.json \
        --annotations manual_annotations.csv \
        --tolerance 1.0 \
        --output validation_results

The output directory must not already exist.

## Matching procedure

Chronological one-to-one matching prioritizes:

1. Maximum number of assigned contact markers
2. Minimum cumulative temporal distance
3. Minimum number of paw-class mismatches

Each RF episode can be assigned only once.

RF episodes starting after the last manual timestamp
plus the matching tolerance are excluded.

Touch and drag annotations are combined to determine
the expected forepaw contact class.

Independent timestamp coverage is additionally evaluated
at nominal tolerances of 0, 0.25, 0.5, 1 and 2 seconds.

The quarter-second window uses a frame radius rounded
down to the nearest integer.

## Historical reproduction

| Metric | Result |
|---|---:|
| Recordings | 58 |
| Manual markers | 865 |
| Matched markers | 794 |
| Unmatched markers | 71 |
| Matching rate | 91.8% |
| Correct paw class among matched markers | 657/794 |
| Reproduced historical tables | 4/4 |

The confusion matrix and temporal coverage results
were also reproduced identically.

## Reference results

- [Reproduction report](reproduction_report.json)
- [Confusion matrix](confusion_matrix.csv)
- [Normalized confusion matrix](confusion_matrix_percent.csv)
- [Batch results](event_match_by_batch.csv)
- [Temporal coverage](temporal_coverage.csv)

## Limitations

Manual timestamps are not exhaustive ground truth.
Unassigned RF episodes are not confirmed false positives.
Matching fractions do not establish full-video
sensitivity, specificity or precision.

Animal-level independence was not fully established.

The original Excel import is not included.
Manual annotations must be normalized beforehand.

Original scientific input data are retained internally.

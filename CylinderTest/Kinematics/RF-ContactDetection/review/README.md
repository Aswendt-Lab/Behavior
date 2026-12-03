# Manual contact review

The review interface allows users to inspect and
correct candidate forepaw contacts using both
synchronized camera perspectives.

## Prepare a review

Run from the RF-ContactDetection directory:

    python review/prepare_review.py \
        --camera1-video /path/to/camera1.mp4 \
        --camera2-video /path/to/camera2.mp4 \
        --camera1-h5 /path/to/camera1.h5 \
        --camera2-h5 /path/to/camera2.h5 \
        --results /path/to/rf_results \
        --output new_review

The pose files must correspond to the RF results.
The output directory must not already exist.

## Open the interface

A graphical desktop session is required.

    python review/review_contacts.py \
        --run-dir new_review

To render a static preview:

    python review/review_contacts.py \
        --run-dir new_review \
        --preview

## Review controls

| Key | Function |
|---|---|
| B | Both forepaws |
| L | Left forepaw |
| R | Right forepaw |
| N | No contact |
| U | Unclear |
| S | Set start frame |
| E | Set end frame |

Additional navigation controls are displayed
in the interface.

Decisions are saved immediately in touch_review.csv.

A previously started review can be resumed by
opening the same review directory.

## Training

Complete all candidates before using the review
for model training.

See [training instructions](../training/README.md).

## Limitations

The interface retains parts of the original
German-language user interface.

Reviewed candidates do not constitute exhaustive
full-video annotations or independent validation.

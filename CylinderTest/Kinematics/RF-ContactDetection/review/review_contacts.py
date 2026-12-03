#!/usr/bin/env python3
"""Review candidate forepaw contacts."""

import argparse
import json
import os
from pathlib import Path

import cv2

import review_helpers as helper
from reviewer import reviewer_class


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--preview",
        action="store_true",
        help="Render a preview without opening a GUI window"
    )

    args = parser.parse_args()

    run = args.run_dir.resolve()

    metadata = json.loads(
        (run / "run_metadata.json").read_text()
    )

    reviewer = reviewer_class(helper)(run, metadata)

    if args.preview:

        try:
            image = reviewer.render()

            target = run / "review_preview.png"

            if not cv2.imwrite(str(target), image):
                raise RuntimeError("Preview export failed.")

            print("Rendered image shape:", image.shape)
            print("Preview:", target)

        finally:
            for reader in reviewer.readers:
                reader.close()

    else:

        if not (
            os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
        ) and os.name == "posix":

            for reader in reviewer.readers:
                reader.close()

            raise RuntimeError(
                "No graphical session detected."
            )

        try:
            reviewer.run()

        finally:
            for reader in reviewer.readers:
                reader.close()


if __name__ == "__main__":
    main()

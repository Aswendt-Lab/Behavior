"""Screen private cohort manifests for shared images, recordings and animals."""

import argparse
from common import read, write, require
from pathlib import Path


def screen(evaluation, development):
    fields = ["image_sha256", "recording_id", "animal_id"]
    require(evaluation and development, "Empty manifest")
    index = {k: {r[k].strip().lower() for r in development} for k in fields}
    for r in evaluation:
        flags = {}
        for k in fields:
            value = r[k].strip().lower()
            flags[k + "_match"] = (
                "yes"
                if value and value in index[k]
                else "unknown"
                if not value or "" in index[k]
                else "no"
            )
        yield dict(**r, **flags)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("evaluation", "development", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    write(args.output, list(screen(read(args.evaluation), read(args.development))))

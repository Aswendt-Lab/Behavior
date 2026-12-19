"""Rescore historical events. Only the exact archived replay is exempt from timing evidence."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from common import (
    CONTACT,
    events,
    fingerprint,
    markers_id,
    protocol,
    read,
    require,
    result,
    save,
    sha,
)


def validate(runs, base, spec):
    require(
        len(runs) == len({r["video_id"] for r in runs}) == 58,
        "Expected 58 distinct recordings",
    )
    inputs = []
    for r in runs:
        folder = base / r["run_dir"]
        meta = folder / "run_metadata.json"
        data = json.loads(meta.read_text())
        fps = data["fps"] if "fps" in data else data["video_metadata_camera1"]["fps"]
        require(float(fps) == spec["fps"], "Expected 30 fps")
        inputs.append(
            (r["video_id"], sha(meta), sha(folder / "touch_frame_predictions.csv"))
        )
    digest = fingerprint(inputs)
    replay = digest == spec["archived_runs_sha256"]
    if not replay:
        for r in runs:
            require(
                r.get("alignment_verified") is True
                and str(r.get("sync_evidence", "")).strip()
                and isinstance(r.get("sync_evidence"), str),
                "Unverified alignment. Provide documented timing evidence for each recording.",
            )
    require(
        len({(base / r["run_dir"]).resolve() for r in runs}) == 58,
        "Repeated run directory",
    )
    return digest, replay


def evaluate(manifest, annotations, output, model):
    spec = protocol()
    require(
        markers_id(read(annotations)) == spec["markers_sha256"],
        "Historical markers differ",
    )
    runs = json.loads(manifest.read_text())["recordings"]
    digest, replay = validate(runs, manifest.resolve().parent, spec)
    subprocess.run(
        [
            sys.executable,
            CONTACT / "validate_contacts.py",
            "--manifest",
            manifest,
            "--annotations",
            annotations,
            "--output",
            output,
            "--tolerance",
            str(spec["tolerance_seconds"]),
        ],
        check=True,
    )
    report = json.loads((output / "validation_report.json").read_text())
    require(
        digest
        == fingerprint(
            [
                (r["video_id"], r["metadata_sha256"], r["predictions_sha256"])
                for r in report["inputs"]
            ]
        ),
        "Inputs changed",
    )
    save(
        output / "contacts.json",
        result(
            model,
            "contacts",
            *events(output),
            archived_replay=replay,
            rf_sha256=report["rf_model_sha256"],
            runs_sha256=digest,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "annotations", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", required=True)
    evaluate(**vars(p.parse_args()))

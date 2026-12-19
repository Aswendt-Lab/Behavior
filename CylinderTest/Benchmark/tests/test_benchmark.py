import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    HERE,
    CONTACT,
    POSE,
    events,
    localization,
    protocol,
    sha,
    read,
    save,
    markers_id,
)
from compare_models import compare
from evaluate_pose import normalize, classify
from evaluate_contacts import validate
from overlap import screen


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.base = json.loads((HERE / "reference_results.json").read_text())
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_reference(self):
        for obj in self.base.values():
            self.assertEqual(obj["protocol_sha256"], sha(HERE / "protocol.yaml"))
        a = self.base["pose"]
        for k, v in localization(POSE).items():
            self.assertEqual(a["percent"][k], v)
        self.assertEqual(a["percent"]["coverage"], 321 / 480 * 100)
        b = self.base["contacts"]
        self.assertEqual(events(CONTACT), (b["counts"], b["percent"]))
        self.assertEqual(b["counts"]["matched"], 794)
        self.assertEqual(b["counts"]["correct"], 657)

    def test_cutoff(self):
        for x, p, expected in [
            (0, 0.5, "shown"),
            (100, 1, "hidden"),
            ("nan", 0.8, "hidden"),
            (5, "nan", "hidden"),
            (1, 0.499, "hidden"),
        ]:
            self.assertEqual(
                classify(dict(x=x, y=0, likelihood=p), dict(width=100, height=100))[1],
                expected,
            )

    def test_keys(self):
        data = dict(frames=[dict(id="f", width=10, height=10)], labels=["paw"])
        row = dict(frame_id="f", bodypart="paw", x=0, y=0, likelihood=1)
        for rows in ([], [row, row], [dict(row, bodypart="other")]):
            with self.assertRaises(ValueError):
                normalize(data, rows)

    def test_evidence(self):
        save(self.root / "run_metadata.json", dict(fps=30))
        (self.root / "touch_frame_predictions.csv").write_text("test")
        runs = [dict(video_id=str(i), run_dir=".") for i in range(58)]
        with self.assertRaisesRegex(ValueError, "Unverified"):
            validate(runs, self.root, protocol())

    def test_markers(self):
        row = dict(
            video_id="v",
            sheet="s",
            annotation_id="a",
            excel_row="1",
            time_sec="2",
            touch_label="left",
            drag_label="",
            annotation_status="finished",
        )
        self.assertNotEqual(markers_id([row]), markers_id([dict(row, time_sec="3")]))

    def test_overlap(self):
        r = dict(image_sha256="", animal_id="A", recording_id="R")
        result = next(screen([r], [dict(r, animal_id="a", recording_id="other")]))
        self.assertEqual([result[k + "_match"] for k in r], ["unknown", "yes", "no"])

    def test_report(self):
        obj = self.base["pose"]
        obj["percent"] = {"coverage": 70}
        path = self.root / "candidate.json"
        save(path, obj)
        dest = self.root / "report"
        compare([path], dest)
        rows = read(dest / "comparison.csv")
        self.assertEqual(float(rows[0]["delta_pp"]), 3.125)
        self.assertEqual(rows[-1]["candidate"], "")
        ET.parse(dest / "comparison.svg")
        obj["protocol_sha256"] = "different"
        path.write_text(json.dumps(obj))
        with self.assertRaises(ValueError):
            compare([path], self.root / "bad")

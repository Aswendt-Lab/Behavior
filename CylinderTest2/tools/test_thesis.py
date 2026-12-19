"""Regression and boundary tests for the original thesis scorers."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from thesis_validation import RF, POSE, read, events, exclusion

sys.path.insert(0, str(RF))
from matching import interval_distance, optimal_matching, analyze_video
from validate_contacts import contact_class


def marker(t, paw="left"):
    return dict(
        time_sec=t,
        expected_paws=paw,
        video_id="example",
        sheet="batch",
        annotation_id="test",
        excel_row=1,
        touch_label=paw,
        drag_label="",
        annotation_status="finished",
    )


def episode(start, end, paw="left"):
    return dict(
        start_s=start,
        end_s=end,
        predicted_class=paw,
        prediction_id="example",
        start_frame=30 * start,
        end_frame_exclusive=30 * end,
    )


class Tests(unittest.TestCase):
    def test_distance(self):
        for t in (2, 3, 4):
            self.assertEqual(interval_distance(t, episode(2, 4)), 0)
        for t in (1, 5):
            self.assertEqual(
                optimal_matching([marker(t)], [episode(2, 4)], 1), [(0, 0)]
            )
        self.assertFalse(optimal_matching([marker(5.1)], [episode(2, 4)], 1))

    def test_monotone(self):
        markers = [marker(2), marker(3)]
        self.assertEqual(len(optimal_matching(markers, [episode(1, 4)], 1)), 1)
        self.assertEqual(
            optimal_matching(markers, [episode(1, 2), episode(3, 4)], 1),
            [(0, 0), (1, 1)],
        )
        self.assertEqual(
            optimal_matching([marker(2)], [episode(0, 1, "right"), episode(3, 4)], 1),
            [(0, 1)],
        )

    def test_censor(self):
        stats, _, _ = analyze_video(
            [marker(3)], [episode(4, 5), episode(6, 7)], 1, {"example": 30}
        )
        self.assertEqual(stats["rf_events_after_cutoff_plus_tolerance"], 1)
        self.assertEqual(stats["one_to_one_matched"], 1)

    def test_paws(self):
        for labels, result in [
            (("left", ""), "left"),
            (("", "right"), "right"),
            (("left", "right"), "both"),
            (("both", "left"), "both"),
        ]:
            self.assertEqual(contact_class(*labels), result)

    def test_exclusion(self):
        row = dict(marker(1), manual_time_in_video="True")
        self.assertEqual(exclusion(dict(row, video_id="0_1031_x")), "development")
        self.assertEqual(exclusion(dict(row, video_id="2_1031_x")), "")

    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = [
                dict(
                    marker(i),
                    manual_time_in_video="True",
                    annotation_id=i,
                    video_id=str(i % 58),
                )
                for i in range(865)
            ]
            with (root / "markers.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
            with self.assertRaisesRegex(ValueError, "Missing runs"):
                events(
                    SimpleNamespace(
                        output=root / "out", matches=root / "markers.csv", runs=root
                    )
                )
            self.assertEqual(
                len(json.loads((root / "out/missing.json").read_text())), 58
            )

    def test_reference(self):
        matrix = read(RF / "confusion_matrix.csv")
        counts = [
            [int(r[k]) for k in ("left", "right", "both", "unmatched")] for r in matrix
        ]
        self.assertEqual(counts, [[14, 1, 90, 23], [2, 4, 33, 9], [4, 7, 639, 39]])
        self.assertEqual(sum(sum(row[:3]) for row in counts), 794)
        self.assertEqual(sum(row[i] for i, row in enumerate(counts)), 657)
        rows = [
            r
            for r in read(POSE / "localization_performance.csv")
            if r["group"] == "Forepaws"
        ]
        self.assertEqual(
            [(int(r["correct"]), int(r["visible_missed"])) for r in rows],
            [(304, 87), (318, 81)],
        )


if __name__ == "__main__":
    unittest.main()

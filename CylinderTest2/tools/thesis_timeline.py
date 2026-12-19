"""Make a private contact timeline from the two assignment tables."""

import argparse
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from thesis_validation import read, require


def render(results, video, output):
    markers = [
        r
        for r in read(results / "manual_marker_event_assignments.csv")
        if r["video_id"] == video
    ]
    events = [
        r for r in read(results / "rf_event_assignments.csv") if r["video_id"] == video
    ]
    require(
        markers and events and not output.exists(), "Check recording or output filename"
    )
    limit = max(float(r["manual_time_s"]) for r in markers) + 1
    c = Canvas(str(output), pagesize=(850, 380))
    c.setFont("Helvetica-Bold", 17)
    c.drawString(40, 339, "Manual contact markers and RF episodes")
    c.setFont("Helvetica", 10)
    c.drawString(
        40, 312, video + "    /    Private historical comparison, 1 s tolerance"
    )

    def x(t):
        return 96 + 700 * float(t) / limit

    for y, name in [(240, "Manual"), (142, "RF")]:
        c.drawString(40, y, name)
        c.setStrokeColor(HexColor("#DDE7EE"))
        c.line(96, y, 796, y)
    for i in range(0, int(limit) + 1, 30):
        c.drawString(x(i), 100, str(i) + " s")
    for r in events:
        start = x(r["rf_start_s"])
        c.setFillColor(HexColor("#087D81" if r["status"] == "matched" else "#9DAAB5"))
        c.rect(start, 138, max(1, x(r["rf_end_s"]) - start), 8, fill=1, stroke=0)
    for r in markers:
        start = x(r["manual_time_s"])
        if r["pred_id"]:
            c.setStrokeColor(HexColor("#87A4B8"))
            c.line(start, 236, (x(r["rf_start_s"]) + x(r["rf_end_s"])) / 2, 147)
        c.setFillColor(HexColor("#123F65" if r["pred_id"] else "#CB5034"))
        c.circle(start, 240, 3, fill=1, stroke=0)
    c.setFillColor(HexColor("#123F65"))
    c.drawString(
        40,
        55,
        "Lines connect assigned pairs. Orange markers are unmatched. Grey intervals are unassigned, with incomplete manual coverage.",
    )
    c.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("video")
    p.add_argument("output", type=Path)
    render(**vars(p.parse_args()))

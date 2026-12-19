"""Rebuild the December validation snapshot from public aggregate files."""

import csv
import json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

base = Path(__file__).resolve().parents[1]
src = base / "experiments/ThesisValidation_M2a"
data = json.loads((src / "coverage_development.json").read_text())
rf = base.parent / "CylinderTest/Kinematics/RF-ContactDetection/validation"
pose = base.parent / "CylinderTest/DLC-Network/validation"


def table_data(path):
    with path.open() as f:
        return list(csv.DictReader(f))


out = base / "docs/reports/CylinderTest2_Handover_Manual_Validation.pdf"
out.parent.mkdir(exist_ok=True)
c = Canvas(str(out), pagesize=(595, 842), invariant=True)
c.setTitle("CylinderTest2 | Thesis validation | Partial results")
navy, teal, amber, slate = "#14324A", "#007972", "#964500", "#445D70"


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, 842 - y - h, w, h, fill=1, stroke=0)


def text(x, y, s, size=10, bold=False, color=navy):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.drawString(x, 842 - y, str(s))


def note(y, s):
    for i, line in enumerate(simpleSplit(s, "Helvetica", 10.5, 502)):
        text(44, y + 15 * i, line, 10.5, False, slate)


def page(n, title, subtitle):
    box(0, 0, 595, 6, teal)
    text(
        44,
        40,
        "ASWENDT LAB    /    CYLINDERTEST2                                     19 DEC 2026     /     PARTIAL",
        10,
        True,
        teal,
    )
    text(44, 80, title, 23, True)
    text(44, 106, subtitle, 11, True, amber)
    box(44, 787, 507, 1, "#C6D9DE")
    text(
        44,
        808,
        "F. Pietsch, bachelor thesis draft V2.6, pp. 22-28 and 32-40     |     Validation update",
        9,
        False,
        slate,
    )
    text(526, 808, f"{n} / 3", 9, True)


def table(y, xs, rows):
    for i, row in enumerate(rows):
        box(
            44,
            y + 24 * i,
            507,
            23,
            navy if not i else ("#E9F3F4" if i % 2 else "#F6F9FB"),
        )
        for x, v in zip(xs, row):
            text(x, y + 24 * i + 16, v, 9.5, not i, "#FFFFFF" if not i else navy)


def heading(y, s):
    text(44, y, s, 14, True)


def bars(y, labels, values):
    for i, (label, v) in enumerate(zip(labels, values)):
        top = y + i * 28
        text(44, top + 11, label, 10, True)
        box(157, top, 315, 14, "#E1EAEE")
        box(157, top, 315 * v / 100, 14, slate if i == 0 else teal)
        text(484, top + 11, f"{v:.1f}%", 10, True)


page(
    1,
    "A   |   Forepaw landmark review",
    "Frozen M2a inference complete. Both human reviews are pending.",
)
note(
    139,
    "The original six pairs contributed 20 time points each from two views. The 240 image hashes match the thesis manifest. Each image contains 17 possible landmark positions.",
)
heading(198, "Displayed forepaw predictions")
a = data["A"]
bars(217, ["DLC6200", "M2a"], [x["forepaw"] / 4.8 for x in a.values()])
note(
    291,
    "Coverage counts finite, in-image points with likelihood at least 0.5. More displayed points can include more mistakes. Only new ratings can establish M2a localization accuracy.",
)
table(
    334,
    [53, 264, 392],
    [["Display counts", "DLC6200", "Frozen M2a"]]
    + [
        [label] + [f"{x[key]} / {n}" for x in a.values()]
        for label, key, n in [
            ("All landmarks", "all", 4080),
            ("Left forepaw", "forepaw_left", 240),
            ("Right forepaw", "forepaw_right", 240),
            ("Both paws pooled", "forepaw", 480),
        ]
    ],
)
heading(488, "Historical human judgments")
rows = [
    r
    for r in table_data(pose / "localization_performance.csv")
    if r["group"] == "Forepaws"
]
table(
    505,
    [53, 242, 338, 435],
    [["Forepaws", "Rater 1", "Rater 2", "M2a"]]
    + [
        [label] + [f"{float(r[key]):.2f}%" for r in rows] + ["Pending"]
        for label, key in [
            ("Correct among displayed", "correct_displayed_percent"),
            ("Including visible misses", "combined_localization_percent"),
        ]
    ]
    + [
        ["Visible but missed", "87", "81", "Pending"],
        ["Visibility F1", "87.91%", "88.49%", "Pending"],
    ],
)
note(
    654,
    "Raters agreed on 304/321 displayed and 135/159 hidden forepaws. Displayed agreement gave kappa 0.139 and AC1 0.946. Mean combined localization was 76.81%.",
)
note(
    715,
    "No identical image hashes among 1,475 pose development images. One of six full animal IDs also appeared in a different session. No independently verified subset is available.",
)
c.showPage()

page(
    2,
    "B   |   Contact events",
    "Historical results reproduced. No new paired inference passed the synchronization check.",
)
note(
    138,
    "58 recordings contributed 865 manual markers. A touch and a drag at one marker contribute the union of paws. Chronological matching allows one episode per marker within one second.",
)
heading(199, "Historical DLC6200 + V4 Random Forest")
matrix = table_data(rf / "confusion_matrix.csv")
table(
    217,
    [53, 192, 270, 348, 433],
    [["Manual / predicted", "Left", "Right", "Both", "Unmatched"]]
    + [
        [r["expected_paws"].title(), r["left"], r["right"], r["both"], r["unmatched"]]
        for r in matrix
    ],
)
table(
    333,
    [53, 302, 443],
    [
        ["Endpoint", "Historical", "M2a + RF"],
        ["Temporal match", "794/865 (91.8%)", "Blocked"],
        ["Class correct among matches", "657/794 (82.7%)", "Blocked"],
        ["Class correct among all markers", "657/865 (76.0%)", "Blocked"],
    ],
)
note(
    457,
    "Only 14/128 left and 4/48 right markers received the correct class. The classifier assigned both paws to 90 left and 33 right markers. Unassigned episodes may lack manual annotation.",
)
heading(521, "Timestamp coverage with episode reuse")
w = table_data(rf / "temporal_coverage.csv")
table(
    538,
    [53, 145, 218, 292, 364, 442],
    [["Annotation", "Exact", "7 frames", "0.5 s", "1 s", "2 s"]]
    + [
        [label] + [r["matched"] for r in w if r["contact_type"] == key]
        for label, key in [("Touch / 862", "touch"), ("Drag / 94", "drag")]
    ],
)
note(
    633,
    "Windows extend in both directions. A positive result means contact of either paw. It does not show that the classifier recognized dragging.",
)
note(
    694,
    "All 116 streams had relative timestamps, silent audio and no capture-time tags. Decoded lengths differed in 26 pairs. No verified camera offsets or clean held-out cohort were available. Five recordings shared animal IDs with RF training.",
)
c.showPage()

page(
    3,
    "Development evidence",
    "CP15 and CP16c address different questions from the two thesis benchmarks.",
)
heading(148, "How the two layers interact")
for i, (title, desc) in enumerate(
    [
        ("Video frames", "Per camera"),
        ("Pose model", "17 landmarks"),
        ("Random Forest", "52 features / paw"),
        ("Episode", "Interval + class"),
    ]
):
    x = 44 + i * 130
    box(x, 166, 116, 54, "#E9F3F4")
    text(x + 8, 188, title, 10, True)
    text(x + 8, 205, desc, 9, False, slate)
    if i < 3:
        text(x + 117, 196, ">", 10, True, teal)
note(
    247,
    "CP15 used 147 development images. M2a median errors were 2.75 and 3.09 pixels for left and right. Legacy labels contain errors. This split informed model selection.",
)
heading(312, "CP16c   /   Frame classification on seven development animals")
bars(
    330,
    ["DLC + refit RF", "M2a + refit RF"],
    [100 * data[k]["correct"] / data[k]["n"] for k in ("B2a", "B2b")],
)
table(
    404,
    [53, 257, 391],
    [["Frame F1", "DLC + refit RF", "M2a + refit RF"]]
    + [
        [label] + [f"{data[k][key]:.2f}%" for k in ("B2a", "B2b")]
        for label, key in [
            ("Left contact", "left_contact"),
            ("Right contact", "right_contact"),
            ("Both", "both"),
            ("None", "none"),
        ]
    ],
)
note(
    551,
    "Bars show exact four-state accuracy on 22,856 reviewed frames. Only six were left-only. RF folds held out one animal at a time. Pose development may overlap. CP17 geometry checks rejected every pair and applied zero corrections.",
)
heading(633, "Different counting rules")
note(
    660,
    "Historical paired-camera analysis groups contacts into episodes. Both paws can participate at different times in one episode.",
)
note(
    711,
    "Proposed CP18A uses one camera and counts only the first contact per rearing cycle. Reset after all four paws return to the floor. Score first drag separately. No cycle results are available.",
)
c.showPage()
c.save()

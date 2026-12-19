"""Generate a Markdown comparison and SVG bars against the frozen baseline."""

import argparse
import json
import re
from pathlib import Path
from common import HERE, require, sha, write


def compare(results, output):
    reference = json.loads((HERE / "reference_results.json").read_text())
    digest = sha(HERE / "protocol.yaml")
    rows = []
    seen = set()
    for path in results:
        obj = json.loads(path.read_text())
        kind, name = obj["benchmark"], obj["model"]
        base = reference[kind]
        require(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._()+/-]{0,79}", name),
            "Use a short plain model name",
        )
        require((name, kind) not in seen, "Duplicate model and benchmark")
        seen.add((name, kind))
        require(
            obj["protocol_sha256"] == base["protocol_sha256"] == digest,
            "Incompatible protocol",
        )
        for key, original in base["percent"].items():
            value = obj["percent"].get(key)
            require(value is None or 0 <= value <= 100, "Invalid percentage")
            rows.append(
                dict(
                    benchmark=kind,
                    model=name,
                    metric=key,
                    reference=original,
                    candidate=value,
                    delta_pp=None if value is None else value - original,
                )
            )
    output.mkdir(parents=True, exist_ok=False)
    write(output / "comparison.csv", rows)
    lines = [
        "# Historical cylinder benchmark",
        "",
        "DLC6200 pose and DLC6200 + RF V4 contact baselines. Differences are percentage points. A dash means unavailable. Coverage alone cannot establish localization accuracy. Camera offsets in the historical replay remain unverified. Animal independence has not been established.",
        "",
        "![Reference and candidate percentages](comparison.svg)",
        "",
        "| Study | Candidate | Metric | Reference | Candidate | Change (pp) |",
        "|---|---|---|---:|---:|---:|",
    ]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{65 + len(rows) * 48}" font-family="sans-serif" font-size="15">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="15" y="24" fill="#334155">Historical benchmark · 0–100%    /    upper bar = reference    /    lower bar = candidate    /    — = unavailable</text>',
    ]
    for i, r in enumerate(rows):
        value = r["candidate"]
        candidate = "—" if value is None else f"{value:.2f}%"
        delta = "—" if value is None else f"{r['delta_pp']:+.2f}"
        label = r["metric"].replace("_", " ")
        lines.append(
            f"| {r['benchmark']} | {r['model']} | {label} | {r['reference']:.2f}% | {candidate} | {delta} |"
        )
        y = 44 + 48 * i
        name = r["model"]
        if len(name) > 34:
            name = name[:31] + "..."
        svg.append(
            f'<text x="15" y="{y + 12}">{name}</text><text x="15" y="{y + 30}" fill="#475569">{label}</text>'
        )
        for offset, v, color in [
            (0, r["reference"], "#475569"),
            (17, value, "#007c75"),
        ]:
            text = "—" if v is None else f"{v:.2f}%"
            svg.append(
                f'<rect x="355" y="{y + offset}" width="{5.5 * (v or 0)}" height="13" fill="{color}"/><text x="918" y="{y + offset + 12}">{text}</text>'
            )
    (output / "comparison.svg").write_text("\n".join(svg + ["</svg>"]))
    (output / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    compare(**vars(p.parse_args()))

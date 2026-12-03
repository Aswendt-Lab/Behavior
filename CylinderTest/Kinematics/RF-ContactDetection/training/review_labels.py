from __future__ import annotations

import numpy as np
import pandas as pd

def review_to_frame_labels(
    review: pd.DataFrame,
    frame_count: int,
    video_id: str,
) -> tuple[pd.DataFrame, dict]:
    """Convert completed event decisions into unambiguous frame labels.

    Only the proposed candidate interval and, for a confirmed touch, the union
    with the manually selected S/E interval are supervised.  The extra visual
    context shown by the GUI is not silently treated as no-contact.
    """
    required = {
        "review_id",
        "event_id",
        "event_type",
        "start_frame",
        "end_frame_exclusive",
        "manual_verdict",
        "manual_start_frame",
        "manual_end_frame_exclusive",
    }
    missing = required - set(review.columns)
    if missing:
        raise RuntimeError(f"touch_review.csv: fehlende Spalten {sorted(missing)}")
    if frame_count < 1:
        raise RuntimeError("Der Review besitzt keine analysierbaren Frames.")

    allowed = {"", "both_touch", "left_touch", "right_touch", "no_touch", "unclear"}
    verdicts = review["manual_verdict"].fillna("").astype(str)
    unknown = sorted(set(verdicts) - allowed)
    if unknown:
        raise RuntimeError(f"Unbekannte manuelle Entscheidungen: {unknown}")
    pending = int(verdicts.eq("").sum())
    if pending:
        raise RuntimeError(
            f"Der Review ist noch nicht vollständig: {pending} Kandidaten sind offen. "
            "Bitte zuerst den review-Befehl abschließen."
        )

    def integer_frame(value: object, label: str) -> int:
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{label} ist keine gültige Framezahl: {value!r}") from error
        if not np.isfinite(number) or abs(number - round(number)) > 1e-6:
            raise RuntimeError(f"{label} ist keine ganzzahlige Framezahl: {value!r}")
        return int(round(number))

    records: list[dict] = []
    clear_event_count = 0
    unclear_event_count = 0
    for _, event in review.iterrows():
        verdict = str(event["manual_verdict"])
        if verdict == "unclear":
            unclear_event_count += 1
            continue

        clear_event_count += 1
        review_id = integer_frame(event["review_id"], "review_id")
        event_id = str(event["event_id"])
        proposal_start = integer_frame(
            event["start_frame"], f"{event_id}/start_frame"
        )
        proposal_end = integer_frame(
            event["end_frame_exclusive"], f"{event_id}/end_frame_exclusive"
        )
        if not (0 <= proposal_start < proposal_end <= frame_count):
            raise RuntimeError(
                f"{event_id}: ungültiger Kandidatenbereich "
                f"[{proposal_start}, {proposal_end}) bei {frame_count} Frames."
            )

        manual_start: int | None = None
        manual_end: int | None = None
        supervised_start = proposal_start
        supervised_end = proposal_end
        if verdict in {"both_touch", "left_touch", "right_touch"}:
            manual_start = integer_frame(
                event["manual_start_frame"], f"{event_id}/manual_start_frame"
            )
            manual_end = integer_frame(
                event["manual_end_frame_exclusive"],
                f"{event_id}/manual_end_frame_exclusive",
            )
            if not (0 <= manual_start < manual_end <= frame_count):
                raise RuntimeError(
                    f"{event_id}: ungültiger manueller Touchbereich "
                    f"[{manual_start}, {manual_end}) bei {frame_count} Frames."
                )
            supervised_start = min(proposal_start, manual_start)
            supervised_end = max(proposal_end, manual_end)

        group_id = f"{video_id}:{event_id}"
        for frame in range(supervised_start, supervised_end):

            inside_proposal = proposal_start <= frame < proposal_end

            inside_manual = (
                manual_start is not None
                and manual_end is not None
                and manual_start <= frame < manual_end
            )

            if not (inside_proposal or inside_manual):
                continue

            inside_touch = (
                manual_start is not None
                and manual_end is not None
                and manual_start <= frame < manual_end
            )
            left_contact = inside_touch and verdict in {"both_touch", "left_touch"}
            right_contact = inside_touch and verdict in {"both_touch", "right_touch"}
            if verdict == "no_touch":
                label_origin = "reviewed_no_touch"
            elif inside_touch:
                label_origin = "reviewed_touch"
            else:
                label_origin = "reviewed_touch_boundary_no_touch"
            records.append(
                {
                    "source_video": video_id,
                    "clip_id": group_id,
                    "review_id": review_id,
                    "event_id": event_id,
                    "event_type": str(event["event_type"]),
                    "manual_verdict": verdict,
                    "label_origin": label_origin,
                    "frame1": frame,
                    "frame2": frame,
                    "left_contact": "contact" if left_contact else "no_contact",
                    "right_contact": "contact" if right_contact else "no_contact",
                }
            )

    if not records:
        raise RuntimeError("Der Review enthält keine eindeutig nutzbaren Frame-Labels.")

    raw = pd.DataFrame(records)
    duplicated = raw.duplicated("frame1", keep=False)
    overlap_frames = sorted(raw.loc[duplicated, "frame1"].unique().tolist())
    conflict_frames: list[int] = []
    if overlap_frames:
        for frame, block in raw.loc[duplicated].groupby("frame1", sort=False):
            if (
                block["left_contact"].nunique() > 1
                or block["right_contact"].nunique() > 1
            ):
                conflict_frames.append(int(frame))
        # Even agreeing overlaps would put the same frame into two CV groups.
        # Excluding all overlaps avoids duplicated training data and leakage.
        raw = raw.loc[~duplicated].copy()

    frame_labels = raw.sort_values("frame1", kind="stable").reset_index(drop=True)
    if frame_labels.empty:
        raise RuntimeError("Alle erzeugten Review-Frames überlappten; Training abgebrochen.")
    summary = {
        "video_id": video_id,
        "total_review_events": int(len(review)),
        "clear_review_events": clear_event_count,
        "unclear_events_excluded": unclear_event_count,
        "pending_events": pending,
        "raw_labeled_rows": int(len(records)),
        "overlapping_frames_excluded": int(len(overlap_frames)),
        "conflicting_frames_among_overlaps": int(len(conflict_frames)),
        "usable_training_frames": int(len(frame_labels)),
        "left_label_counts": frame_labels["left_contact"].value_counts().to_dict(),
        "right_label_counts": frame_labels["right_contact"].value_counts().to_dict(),
        "manual_verdict_counts": verdicts.value_counts().to_dict(),
    }
    return frame_labels, summary

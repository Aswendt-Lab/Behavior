from collections import defaultdict

def interval_distance(t, event):
    # RF event is [start_s, end_s). Marker inside => distance zero.
    return max(event["start_s"] - t, t - event["end_s"], 0.0)

def optimal_matching(markers, episodes, tolerance):
    """Monotone 1:1 max-cardinality min-time-distance matching.

    Ties favor fewer mismatched paw classes; never use a matched RF episode twice.
    This is appropriate for chronological non-overlapping physical contact episodes.
    """
    m, n = len(markers), len(episodes)
    dp = [[(0, 0, 0) for _ in range(n+1)] for _ in range(m+1)]
    paths = [["" for _ in range(n+1)] for _ in range(m+1)]
    for i in range(1, m+1):
        paths[i][0] = "M"
    for j in range(1, n+1):
        paths[0][j] = "R"
    for i in range(1, m+1):
        for j in range(1, n+1):
            options = [(dp[i-1][j], "M"), (dp[i][j-1], "R")]
            d = interval_distance(markers[i-1]["time_sec"], episodes[j-1])
            if d <= tolerance + 1e-9:
                prev = dp[i-1][j-1]
                mismatch = int(markers[i-1]["expected_paws"] !=
                               episodes[j-1]["predicted_class"])
                # Priority: match count, smaller absolute time distance,
                # then fewer model-episode class mismatches.
                options.append(((prev[0] + 1,
                                 prev[1] - round(d * 1000),
                                 prev[2] - mismatch), "B"))
            dp[i][j], paths[i][j] = max(options, key=lambda x: x[0])
    i, j = m, n
    matches = []
    while i and j:
        p = paths[i][j]
        if p == "B":
            matches.append((i-1, j-1))
            i -= 1
            j -= 1
        elif p == "M":
            i -= 1
        else:
            j -= 1
    return matches[::-1]

def analyze_video(markers, all_episodes, tolerance, root):
    video = markers[0]["video_id"]
    markers = sorted(markers, key=lambda r: (r["time_sec"], r["excel_row"]))
    fps, fps_source = fps_for_video(video, root)
    cutoff = max(x["time_sec"] for x in markers)
    episodes = []
    after_cap = 0
    for original in all_episodes:
        e = dict(original)
        e["start_s"] = e["start_frame"] / fps
        e["end_s"] = e["end_frame_exclusive"] / fps
        if e["start_s"] > cutoff + tolerance:
            after_cap += 1
        elif e["end_s"] >= 0:
            episodes.append(e)
    episodes.sort(key=lambda x: (x["start_frame"], x["end_frame_exclusive"]))
    matched = optimal_matching(markers, episodes, tolerance)
    by_manual = dict(matched)
    by_rf = {j: i for i, j in matched}
    manual_rows, rf_rows = [], []
    for i, m in enumerate(markers):
        j = by_manual.get(i)
        e = episodes[j] if j is not None else None
        cls = e["predicted_class"] if e else ""
        d = interval_distance(m["time_sec"], e) if e else None
        manual_rows.append({
            "sheet": m["sheet"], "video_id": video,
            "annotation_id": m["annotation_id"], "excel_row": m["excel_row"],
            "manual_time_s": m["time_sec"], "touch_label": m["touch_label"],
            "drag_label": m["drag_label"], "expected_paws": m["expected_paws"],
            "pred_id": e["prediction_id"] if e else "",
            "rf_start_s": round(e["start_s"], 3) if e else "",
            "rf_end_s": round(e["end_s"], 3) if e else "",
            "rf_class": cls, "distance_s": round(d, 3) if e else "",
            "status": "matched" if e else "unmatched_manual",
            "episode_paw_class_agrees": (
                int(cls == m["expected_paws"]) if e else ""),
            "annotation_cutoff_s": cutoff
        })
    interior_unmatched = 0
    boundary_unmatched = 0
    for j, e in enumerate(episodes):
        i = by_rf.get(j)
        if i is not None:
            status = "matched"
        elif e["end_s"] < cutoff - tolerance:
            status = "unassigned_in_observed_window"
            interior_unmatched += 1
        else:
            status = "unassigned_near_annotation_end"
            boundary_unmatched += 1
        rf_rows.append({
            "sheet": markers[0]["sheet"], "video_id": video,
            "prediction_id": e["prediction_id"],
            "rf_start_s": round(e["start_s"], 3),
            "rf_end_s": round(e["end_s"], 3),
            "predicted_class": e["predicted_class"],
            "matched_annotation_id": markers[i]["annotation_id"] if i is not None else "",
            "status": status,
            "annotation_cutoff_s": cutoff
        })
    matched_n = len(matched)
    per_video = {
        "sheet": markers[0]["sheet"], "video_id": video,
        "annotation_status": markers[0]["annotation_status"],
        "manual_markers": len(markers),
        "manual_touch_markers": sum(bool(m["touch_label"]) for m in markers),
        "manual_drag_markers": sum(bool(m["drag_label"]) for m in markers),
        "cutoff_s": cutoff, "fps": fps, "fps_source": fps_source,
        "rf_events_full_video": len(all_episodes),
        "rf_events_within_cutoff_plus_tolerance": len(episodes),
        "rf_events_after_cutoff_plus_tolerance": after_cap,
        "one_to_one_matched": matched_n,
        "manual_unmatched": len(markers) - matched_n,
        "manual_matching_percent": round(100*matched_n/len(markers), 1),
        "rf_unassigned_inside_window": interior_unmatched,
        "rf_unassigned_boundary_uncertain": boundary_unmatched,
        "matched_paw_episode_class": sum(x["episode_paw_class_agrees"] == 1 for x in manual_rows)
    }
    return per_video, manual_rows, rf_rows

def by_batch(videos):
    grouped = defaultdict(list)
    for x in videos:
        grouped[x["sheet"]].append(x)
    out = []
    for sheet, a in sorted(grouped.items()):
        s = lambda key: sum(x[key] for x in a)
        N, matched = s("manual_markers"), s("one_to_one_matched")
        out.append({
            "sheet": sheet, "videos": len(a), "manual_markers": N,
            "matched_one_to_one": matched,
            "manual_unmatched": N - matched,
            "manual_matching_percent": round(100*matched/N, 1) if N else 0,
            "rf_within_cutoff_plus_tolerance": s("rf_events_within_cutoff_plus_tolerance"),
            "rf_after_cutoff_plus_tolerance": s("rf_events_after_cutoff_plus_tolerance"),
            "rf_unassigned_inside_window": s("rf_unassigned_inside_window"),
            "rf_unassigned_boundary_uncertain": s("rf_unassigned_boundary_uncertain"),
        })
    return out


def fps_for_video(video, metadata):
    return float(metadata[video]), "metadata"

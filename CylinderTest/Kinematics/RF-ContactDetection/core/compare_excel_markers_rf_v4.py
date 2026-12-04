"""Inference helpers extracted from the original CylinderTest RF pipeline."""

import numpy as np


import pandas as pd


def truthy(column):
    return column.fillna(False).astype(str).str.strip().str.lower().isin(
        ('true', '1', '1.0', 'yes')
    ).to_numpy(dtype=bool)


def load_pose_prediction(run, min_frames, max_gap):
    path = run / 'touch_frame_predictions.csv'
    d = pd.read_csv(path)
    need = ['frame1', 'predicted_left_rearing_gated', 'predicted_right_rearing_gated']
    missing = [key for key in need if key not in d.columns]
    if missing:
        raise ValueError(f'{path.name} missing columns {missing}')
    d = d.sort_values('frame1').reset_index(drop=True)
    frames = d['frame1'].to_numpy(dtype=int)
    if len(frames) == 0 or np.any(np.diff(frames) != 1):
        raise ValueError(f'Non-contiguous/empty frames in {path}')
    left = truthy(d['predicted_left_rearing_gated'])
    right = truthy(d['predicted_right_rearing_gated'])
    active = left | right
    locations = np.flatnonzero(active)
    raw = []
    if len(locations):
        splits = np.flatnonzero(np.diff(frames[locations]) > 1) + 1
        raw = [x for x in np.split(locations, splits) if len(x) >= min_frames]

    # Filter out too-short RF segments before merging, as in our previous validation.
    clusters = []
    for indices in raw:
        start = int(frames[indices[0]])
        end = int(frames[indices[-1]]) + 1
        if clusters and start - clusters[-1]['end'] <= max_gap:
            c = clusters[-1]
            c['end'] = max(c['end'], end)
            c['pieces'].append(indices)
        else:
            clusters.append({'start': start, 'end': end, 'pieces': [indices]})

    valid_l = np.zeros(len(frames), dtype=bool)
    valid_r = np.zeros(len(frames), dtype=bool)
    cluster_rows = []
    for n, c in enumerate(clusters, start=1):
        indices = np.concatenate(c['pieces'])
        valid_l[indices] = left[indices]
        valid_r[indices] = right[indices]
        l_present = bool(left[indices].any())
        r_present = bool(right[indices].any())
        label = 'both' if l_present and r_present else ('left' if l_present else 'right')
        cluster_rows.append({'prediction_id': f'PRED{n:04d}',
                             'start_frame': c['start'], 'end_frame_exclusive': c['end'],
                             'predicted_class': label,
                             'raw_segments_merged': len(c['pieces']),
                             'active_frames': int(len(indices))})
    return frames, valid_l, valid_r, len(raw), cluster_rows


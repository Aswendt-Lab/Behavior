import numpy as np

def detection_at_timestamp(seconds, fps, frame_numbers, left, right, tolerance_sec, offset_sec):
    center = int(round((float(seconds) + offset_sec) * fps))
    win = int(round(tolerance_sec * fps))
    # We query around a time point; it is NOT a ground-truth contact interval.
    lo, hi = center - win, center + win
    i = int(np.searchsorted(frame_numbers, lo, side='left'))
    j = int(np.searchsorted(frame_numbers, hi, side='right'))
    l, r = left[i:j], right[i:j]
    active = l | r
    if bool(active.any()):
        active_frames = frame_numbers[i:j][active]
        nearest = int(active_frames[np.argmin(np.abs(active_frames - center))])
        dist = int(nearest - center)
    else:
        nearest, dist = None, None
    return {
        'found_any': bool(active.any()),
        'found_left': bool(l.any()), 'found_right': bool(r.any()),
        'found_both_same_frame': bool((l & r).any()),
        'nearest_pred_frame': nearest, 'offset_frames': dist,
        'target_frame': center,
    }

def has_expected_paw(label, hit):
    if label == 'both':
        return hit['found_left'] and hit['found_right']
    if label == 'left':
        return hit['found_left']
    if label == 'right':
        return hit['found_right']
    return False

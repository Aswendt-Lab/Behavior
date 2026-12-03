"""Inference helpers extracted from the original CylinderTest RF pipeline."""

import cv2


import numpy as np


import pandas as pd


def boolean(series):
    values = series.astype(str).str.lower().str.strip().map(
        {'true': True, 'false': False, '1': True, '0': False, '1.0': True, '0.0': False})
    if values.isna().any():
        raise ValueError(f'Ungueltige Wahrheitswerte: {series.name}')
    return values.to_numpy(bool)


def roi_evidence(poses, polygons, parts, cutoff, margin=20.0):
    """Any confident forepaw inside/near either polygon; unknown stays closed."""
    cameras = {}
    for camera, (pose, polygon) in enumerate(zip(poses, polygons), 1):
        evidence = np.zeros(len(pose), dtype=bool)
        contour = np.asarray(polygon, dtype=np.float32)
        for part in parts:
            xy = pose[[part+'_x', part+'_y']].to_numpy(float)
            likelihood = pose[part+'_likelihood'].to_numpy(float)
            valid = np.isfinite(xy).all(axis=1) & np.isfinite(likelihood) & (likelihood >= cutoff)
            for frame in np.flatnonzero(valid):
                distance = cv2.pointPolygonTest(contour, tuple(map(float, xy[frame])), True)
                evidence[frame] |= distance >= -margin
        cameras[f'cam{camera}'] = pd.Series(evidence.astype(float))
    return cameras


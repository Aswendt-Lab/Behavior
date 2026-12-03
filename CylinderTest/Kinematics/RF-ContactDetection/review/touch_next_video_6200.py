"""Inference helpers extracted from the original CylinderTest RF pipeline."""

import importlib.util


import re


import sys


import numpy as np


import pandas as pd


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_pose(path, expected_frames, helper, minimum=None):
    data = pd.read_hdf(path)
    lower = max(1, expected_frames - 1) if minimum is None else minimum
    if not 0 < lower <= len(data) <= expected_frames:
        raise ValueError(f'{path}: {len(data)} Poseframes fuer {expected_frames} Videoframes.')
    if not np.array_equal(data.index.to_numpy(), np.arange(len(data))):
        raise ValueError('Poseframes muessen lueckenlos bei Frame 0 beginnen.')
    scorers = helper.h5_scorers(data)
    if len(scorers) != 1 or not re.search(r'snapshot[-_]6200(?:\D|$)', scorers[0]):
        raise ValueError(f'Kein eindeutiger DLC6200-Scorer: {scorers}')
    return helper.load_pose(path, expected_snapshot=None)


def predict(poses, bundle, fps, helper, roi):
    frames, geometry = helper.predict_fixed_classifier(poses, bundle, fps, 20., 2)
    polygons = [helper.rearing_zone_polygon(helper.estimate_cylinder_landmarks(p)) for p in poses]
    for side in ('left', 'right'):
        frames[f'predicted_{side}_roi06'] = frames[f'predicted_{side}_rearing_gated']
    membership = roi.roi_evidence(poses, polygons, helper.PAW_PARTS.values(), .5, 20.)
    for side in ('left', 'right'):
        states = roi.boolean(frames[f'predicted_{side}_model'])
        raw, allowed, gated = helper.apply_rearing_zone_gate(states, membership, 2, bundle['postprocess'])
        frames[f'rearing_roi_{side}_raw'] = raw
        frames[f'rearing_roi_{side}_allowed'] = allowed
        frames[f'predicted_{side}_rearing_gated'] = gated
        frames[f'predicted_{side}'] = gated
    frames['predicted_both_roi06'] = frames.predicted_left_roi06 & frames.predicted_right_roi06
    frames['predicted_both'] = frames.predicted_left & frames.predicted_right
    frames['predicted_both_rearing_gated'] = frames.predicted_both
    return frames, geometry, polygons


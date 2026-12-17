"""Verify CP15 using the bundled validation set or a full experiment archive."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import median

MODELS = {
    'M2a': 'CP09_MouseIdentity/models/M2a_MouseViT_768',
    'M4b': 'CP13_FinalOptimization/models/M4b_ForepawSpecialist_40k',
    'M4d': 'CP13_FinalOptimization/models/M4d_Animal9_40k',
    'M4c': 'CP13_FinalOptimization/models/M4c_FullLandmarkControl_40k',
}


def pose_table(path):
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        scorer, parts, coords = next(reader), next(reader), next(reader)
        keys = list(zip(parts, coords))
        rows = {}
        for row in reader:
            if row[0] in rows or len(row) != len(keys):
                raise ValueError(f'Invalid row in {path.name}')
            rows[row[0]] = dict(zip(keys, row))
    return rows


def metrics(truth, predicted, frames, paw):
    errors = []
    annotated = 0
    for frame in frames:
        xy = [float(truth[frame][paw, c] or 'nan') for c in ('x', 'y')]
        if not all(map(math.isfinite, xy)):
            continue
        annotated += 1
        row = predicted[frame]
        guess = [float(row[paw, c] or 'nan') for c in ('x', 'y')]
        if float(row[paw, 'likelihood'] or 'nan') >= .5 and all(map(math.isfinite, guess)):
            errors.append(math.dist(xy, guess))
    n = len(errors)
    ordered = sorted(errors)
    pos = (n - 1) * .95
    lo = int(pos)
    p95 = ordered[lo] + (pos - lo) * (ordered[math.ceil(pos)] - ordered[lo])
    return dict(annotated=annotated, detected=n, missed=annotated-n,
                coverage=100*n/annotated, RMSE=math.sqrt(sum(e*e for e in errors)/n),
                median=median(errors), P95=p95, over50=sum(e > 50 for e in errors),
                correct25=100*sum(e <= 25 for e in errors)/annotated)


def verify_summary(reference, readme):
    """Check the published pooled table using only the per-paw CSV."""
    lines = readme.read_text().replace('**', '').splitlines()
    for model in MODELS:
        paws = [reference[model, 'forepaw_' + side] for side in ('left', 'right')]
        total = sum(int(r['annotated']) for r in paws)
        detected = sum(int(r['detected']) for r in paws)
        squared = sum(int(r['detected']) * float(r['RMSE'])**2 for r in paws)
        correct = sum(int(r['annotated']) * float(r['correct25']) for r in paws)
        large = sum(int(r['over50']) for r in paws)
        expected = [f'{math.sqrt(squared/detected):.2f}', f'{100*detected/total:.2f}%',
                    f'{correct/total:.2f}%', str(large), str(total-detected)]
        line, = [line for line in lines if line.startswith(f'| {model} |')]
        actual = [cell.strip() for cell in line.strip('|').split('|')][2:]
        if total != 272 or actual != expected:
            raise ValueError(f'{model} summary differs from CSV: {actual} vs {expected}')
    print('All four README rows match the aggregate CSV.')


def verify_images(dataset, truth):
    checksums = {}
    for line in (dataset / 'images.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if name in checksums:
            raise ValueError(f'Duplicate checksum for {name}')
        checksums[name] = digest
    images = {p.relative_to(dataset).as_posix() for p in (dataset / 'images').glob('*.png')}
    if len(images) != 147 or images != truth.keys() or images != checksums.keys():
        raise ValueError('Image files, annotations and checksums must match exactly')
    for name in sorted(images):
        if hashlib.sha256((dataset / name).read_bytes()).hexdigest() != checksums[name]:
            raise ValueError(f'Checksum failed for {name}')
    print('All 147 images match the annotations and SHA-256 manifest.')


def verify(root=None):
    project = Path(__file__).resolve().parents[1]
    report = project / 'docs/results/final_pose_metrics_pcutoff05.csv'
    with report.open(newline='') as stream:
        reference = {(row['model'], row['paw']): row for row in csv.DictReader(stream)}
    verify_summary(reference, project / 'README.md')
    if root is None:
        dataset = project / 'validation'
        truth = pose_table(dataset / 'annotations.csv')
        verify_images(dataset, truth)
    else:
        experiments = root / 'experiments'
        truth = pose_table(experiments / MODELS['M2a'] / 'CollectedData_C1_train.csv')
    validation = None
    for model, folder in MODELS.items():
        if root is None:
            pred = pose_table(dataset / 'predictions' / f'{model}.csv')
        else:
            pred = pose_table(experiments / folder / 'predictions.csv')
        frames = {key for key, row in pred.items() if row['', ''] == 'validation'}
        if pred.keys() != truth.keys() or len(frames) != 147 or (
                validation is not None and validation != frames):
            raise ValueError(f'{model} image IDs or split differ')
        validation = frames
        for paw in ('forepaw_left', 'forepaw_right'):
            observed = metrics(truth, pred, frames, paw)
            for name, value in observed.items():
                expected = float(reference[model, paw][name])
                if not math.isclose(value, expected, abs_tol=1e-5):
                    raise ValueError(f'{model} {paw} {name}: {value} vs {expected}')
        print(f'{model} passed for both paws on {len(frames)} images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, help='Archive containing experiments/')
    verify(parser.parse_args().root)

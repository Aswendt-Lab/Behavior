from __future__ import annotations

import argparse

from collections import Counter, defaultdict

import colorsys

import copy

import csv

from datetime import datetime, timezone

import hashlib

import html

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import json

import math

import os

from pathlib import Path

import re

import secrets

import shutil

import signal

import subprocess

import sys

import tempfile

import threading

import traceback

from urllib.parse import urlparse

import webbrowser

PROTOCOL = {
    'correct': 'Der Punkt sitzt auf der vorgesehenen anatomischen Landmarke.',
    'near': 'Leicht versetzt, aber noch eindeutig nahe der vorgesehenen Landmarke. Beide Personen verwenden dieselbe Definition.',
    'wrong': 'Deutlich daneben, auf einer anderen Struktur oder außerhalb des Bildes.',
    'missing': 'Kein Modellpunkt für eine im Bild beurteilbare Landmarke vorhanden.',
    'unassessable': 'Die Landmarke ist verdeckt oder im Bild nicht zuverlässig lokalisierbar. Geht nicht in die vier Fehleranteile ein.',
}

FRAME_FIELDS = ['frame_id', 'pair_id', 'camera', 'video_name', 'source_video', 'original_frame_index',
                'source_image', 'image_path', 'bodypart', 'x', 'y', 'likelihood', 'inside_image',
                'checkpoint', 'snapshot', 'iteration', 'inference_row', 'h5_path', 'prediction_source']

def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()

def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()

def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_csv(path, rows, fields):
    import io
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, '\ufeff' + stream.getvalue())

def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None

def integer(value):
    value = finite(value)
    if value is None or value < 0 or not value.is_integer():
        raise ValueError('Frameindex muss eine nichtnegative ganze Zahl sein.')
    return int(value)

def select_checkpoint(project, snapshot, iteration=None, checkpoint=None):
    if checkpoint:
        choices = [checkpoint.expanduser().resolve()]
    else:
        root = project / 'dlc-models-pytorch'
        pattern = f'iteration-{iteration}' if iteration is not None else 'iteration-*'
        choices = sorted(root.glob(f'{pattern}/*/train/snapshot-{snapshot}.pt'))
    if len(choices) != 1 or not choices[0].is_file():
        options = '\n'.join(str(path) for path in choices) or '(keine)'
        raise ValueError(f'Snapshot {snapshot} nicht eindeutig gefunden:\n{options}\n'
                         '--iteration N oder --checkpoint /vollständiger/pfad/snapshot-N.pt angeben.')
    path = choices[0]
    iteration_match = re.fullmatch(r'iteration-(\d+)', path.parents[2].name)
    model_match = re.search(r'-trainset(\d+)shuffle(\d+)$', path.parents[1].name)
    if (path.name != f'snapshot-{snapshot}.pt' or iteration_match is None or model_match is None
            or iteration is not None and int(iteration_match[1]) != iteration):
        raise ValueError('Checkpointpfad passt nicht zu Snapshot, Iteration oder DLC-Modellstruktur.')
    return path, int(iteration_match[1]), int(model_match[1]), int(model_match[2])

def lossless_clip(images, destination, cv2):
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg fehlt in der aktiven Umgebung.')
    originals = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in images]
    if any(image is None for image in originals):
        raise ValueError('Mindestens ein ausgewähltes PNG lässt sich nicht lesen.')
    if any(image.shape != originals[0].shape for image in originals):
        raise ValueError('Unterschiedliche Bildgrößen innerhalb eines Videos.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='clip_pngs_', dir=destination.parent) as directory:
        directory = Path(directory)
        for index, source in enumerate(images):
            target = directory / f'frame{index:06d}.png'
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                   '-framerate', '1', '-start_number', '0', '-i', str(directory / 'frame%06d.png'),
                   '-frames:v', str(len(images)), '-c:v', 'ffv1', '-pix_fmt', 'bgr0',
                   '-threads', '1', str(destination)]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError('FFV1-Inferenzclip fehlgeschlagen: ' + result.stderr[-3000:])
    capture = cv2.VideoCapture(str(destination))
    try:
        for index, original in enumerate(originals):
            ok, decoded = capture.read()
            if not ok or decoded.shape != original.shape or (decoded != original).any():
                raise ValueError(f'Inferenzclip stimmt bei Bild {index} nicht pixelgenau mit PNG überein.')
        if capture.read()[0]:
            raise ValueError('Inferenzclip enthält zusätzliche Frames.')
    finally:
        capture.release()

def parse_pose(path, labels, snapshot, expected_count, frame_indices=None, video_frame_count=None):
    import pandas as pd
    table = pd.read_hdf(path)
    if frame_indices is None and len(table) != expected_count:
        raise ValueError(f'DLC lieferte {len(table)} Zeilen für {expected_count} Bilder.')
    if video_frame_count is not None and abs(len(table) - int(video_frame_count)) > 1:
        raise ValueError('Vorhandene H5 ist gegenüber dem protokollierten Originalvideo unvollständig.')
    if not isinstance(table.columns, pd.MultiIndex):
        raise ValueError('DLC-H5 ohne erwartete MultiIndex-Spalten.')
    names = list(table.columns.names)
    if not {'scorer', 'bodyparts', 'coords'} <= set(names):
        raise ValueError(f'Unerwartete DLC-Spaltenebenen: {names}')
    scorers = list(table.columns.get_level_values('scorer').unique())
    if len(scorers) != 1 or not re.search(rf'snapshot[-_]{snapshot}(?:\D|$)', str(scorers[0])):
        raise ValueError(f'Vorhersagescorer passt nicht zu Snapshot {snapshot}: {scorers}')
    if 'individuals' in names:
        individuals = table.columns.get_level_values('individuals').unique()
        if len(individuals) != 1:
            raise ValueError('Mehrere Tiere in der H5; diese Bewertung erwartet eine Maus.')
    index_values = [integer(value) for value in table.index]
    if index_values != list(range(len(table))):
        raise ValueError('DLC-Frameindex ist nicht die erwartete lückenlose Videoreihenfolge.')
    if frame_indices is not None:
        indices = [integer(index) for index in frame_indices]
        if (len(indices) != expected_count or len(set(indices)) != len(indices)
                or any(index >= len(table) for index in indices)):
            raise ValueError('Ausgewählte Originalframes fehlen in der H5 oder sind doppelt.')
        table = table.iloc[indices]
    values = []
    for position in range(expected_count):
        points = []
        for label in labels:
            point = {'bodypart': label}
            for coordinate in ('x', 'y', 'likelihood'):
                columns = [column for column in table.columns
                           if column[names.index('bodyparts')] == label
                           and column[names.index('coords')] == coordinate]
                if len(columns) > 1:
                    raise ValueError(f'Mehrdeutige Vorhersage für {label}/{coordinate}.')
                point[coordinate] = finite(table.iloc[position][columns[0]]) if columns else None
            if point['likelihood'] is not None and not 0 <= point['likelihood'] <= 1:
                raise ValueError('Likelihood außerhalb 0–1.')
            points.append(point)
        values.append(points)
    return values

def draw_overlay(image, points, colors, cv2, pcutoff=0.6):
    result = image.copy()
    for index, point in enumerate(points):
        if (not point['inside_image']
                or point.get('likelihood') is None
                or not float(point['likelihood']) >= pcutoff):
            continue
        red, green, blue = colors[index]
        xy = (int(round(point['x'])), int(round(point['y'])))
        cv2.circle(result, xy, 3, (blue, green, red), -1, cv2.LINE_AA)
        text = f"{index + 1} {point['bodypart']}"
        x = min(max(xy[0] + 6, 0), max(0, image.shape[1] - 180))
        y = min(max(xy[1] - 7, 14), image.shape[0] - 4)
        cv2.putText(result, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (blue, green, red), 1, cv2.LINE_AA)
    return result


def main():

    import cv2
    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions

    parser = argparse.ArgumentParser(
        description="Prepare a two-rater pose validation dataset"
    )

    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--pcutoff", type=float, default=0.5)

    args = parser.parse_args()

    project = args.project.resolve()
    manifest = args.manifest.resolve()
    output = args.output.resolve()

    assert not output.exists(), "Output already exists"
    assert 0 <= args.pcutoff <= 1

    config = project / "config.yaml"
    cfg = auxiliaryfunctions.read_config(str(config))

    assert Path(cfg["project_path"]).resolve() == project
    assert not cfg.get("multianimalproject", False)
    assert not cfg.get("cropping", False)

    labels = list(cfg["bodyparts"])

    assert labels and len(set(labels)) == len(labels)
    assert labels != ["MULTI"]

    checkpoint, iteration, trainset, shuffle = select_checkpoint(
        project, args.snapshot, int(cfg["iteration"])
    )

    assert set(checkpoint.parent.glob("snapshot*.pt")) == {checkpoint}
    assert cfg["snapshotindex"] in [-1, 0]

    matching = [
        i for i, fraction in enumerate(cfg["TrainingFraction"])
        if round(float(fraction) * 100) == trainset
    ]

    assert len(matching) == 1

    model = {
        "snapshot": args.snapshot,
        "iteration": iteration,
        "shuffle": shuffle,
        "trainingsetindex": matching[0],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "config_path": str(config),
        "config_sha256": sha256(config),
        "dlc_version": str(deeplabcut.__version__)
    }

    rows = read_csv(manifest)

    assert rows, "Empty frame manifest"

    required = {
        "image_path", "video_path", "frame_index",
        "pair_id", "camera"
    }

    assert required <= set(rows[0])

    groups = defaultdict(list)
    seen = set()

    for row in rows:

        row["frame_index"] = integer(row["frame_index"])
        row["camera"] = integer(row["camera"])

        assert row["frame_index"] >= 0
        assert row["camera"] in (1, 2)

        for column in ["image_path", "video_path"]:

            path = Path(row[column]).expanduser()

            if not path.is_absolute():
                path = manifest.parent / path

            row[column] = str(path.resolve())

        image = Path(row["image_path"])

        assert image.is_file()
        assert image.suffix.lower() == ".png"

        key = (row["video_path"], row["frame_index"])

        assert key not in seen, "Duplicate source frame"

        seen.add(key)
        groups[row["video_path"]].append(row)

    output.mkdir()
    (output / "images").mkdir()
    (output / "overlays").mkdir()

    colors = [
        tuple(round(c * 255) for c in colorsys.hsv_to_rgb(
            (i * 0.618034) % 1, .72, .97
        ))
        for i in range(len(labels))
    ]

    frames = []
    prediction_rows = []

    for number, (video, group) in enumerate(sorted(groups.items()), 1):

        group = sorted(group, key=lambda r: r["frame_index"])

        assert len({(r["pair_id"], r["camera"]) for r in group}) == 1

        batch = output / "inference" / f"video{number:03d}"
        batch.mkdir(parents=True)

        images = []

        for row in group:

            frame_id = f"f{len(frames) + len(images):06d}"
            path = output / "images" / f"{frame_id}.png"

            shutil.copy2(row["image_path"], path)

            assert sha256(path) == sha256(Path(row["image_path"]))

            images.append(path)

        clip = batch / "selected_frames.avi"

        lossless_clip(images, clip, cv2)

        deeplabcut.analyze_videos(
            str(config),
            [str(clip)],
            videotype=".avi",
            shuffle=shuffle,
            trainingsetindex=matching[0],
            destfolder=str(batch),
            save_as_csv=True
        )

        h5_files = [
            p for p in batch.glob("selected_frames*.h5")
            if "filtered" not in p.stem.lower()
        ]

        assert len(h5_files) == 1

        h5 = h5_files[0]

        poses = parse_pose(
            h5, labels, args.snapshot, len(group)
        )

        for index, (row, path, points) in enumerate(
            zip(group, images, poses)
        ):

            image = cv2.imread(str(path))

            assert image is not None

            height, width = image.shape[:2]

            for point in points:

                x, y = point["x"], point["y"]

                point["inside_image"] = (
                    x is not None and y is not None
                    and 0 <= x < width
                    and 0 <= y < height
                )

            frame = {
                "id": path.stem,
                "image": f"images/{path.name}",
                "overlay": f"overlays/{path.name}",
                "image_sha256": sha256(path),
                "source_image": row["image_path"],
                "pair_id": row["pair_id"],
                "camera": row["camera"],
                "source_video": video,
                "video_name": Path(video).stem,
                "original_frame_index": row["frame_index"],
                "width": width,
                "height": height,
                "selection_reason": row.get("selection_reason", ""),
                "prediction_source": "new_selected_frames_clip",
                "h5_path": str(h5),
                "h5_row": index,
                "points": points
            }

            assert cv2.imwrite(
                str(output / frame["overlay"]),
                draw_overlay(image, points, colors, cv2, args.pcutoff)
            )

            frames.append(frame)

            for p in points:

                prediction_rows.append(dict(zip(FRAME_FIELDS, [
                    frame["id"], frame["pair_id"], frame["camera"],
                    frame["video_name"], video,
                    frame["original_frame_index"],
                    row["image_path"], frame["image"],
                    p["bodypart"], p["x"], p["y"], p["likelihood"],
                    p["inside_image"], str(checkpoint),
                    args.snapshot, iteration, index, str(h5),
                    frame["prediction_source"]
                ])))

        print("Prepared:", len(group), "frames from", Path(video).name)

    assert sha256(checkpoint) == model["checkpoint_sha256"]

    dataset = {
        "format_version": 1,
        "model": model,
        "pcutoff": args.pcutoff,
        "labels": labels,
        "colors": ["#%02x%02x%02x" % c for c in colors],
        "protocol": {
            k: v for k, v in PROTOCOL.items()
            if k in ["correct", "near", "wrong"]
        },
        "source_manifest": str(manifest),
        "source_manifest_sha256": sha256(manifest),
        "frames": frames
    }

    dataset["dataset_id"] = json_hash(dataset)

    write_csv(output / "predictions.csv", prediction_rows, FRAME_FIELDS)

    shutil.copy2(manifest, output / "selected_frames_source.csv")

    write_json(output / "model_info.json", model)

    # The dataset becomes ready only after all images
    # and prediction files have been written.
    write_json(output / "dataset.json", dataset)

    print("VALIDATION DATASET PREPARED")
    print("Frames:", len(frames))
    print("Landmarks:", len(labels))
    print("Observations:", len(prediction_rows))
    print("Output:", output)


if __name__ == "__main__":
    main()

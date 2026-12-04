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

RATINGS = {'correct': 'Stimmt', 'near': 'Nah dran', 'wrong': 'Falsch'}

PROTOCOL = {
    'correct': 'Der Punkt sitzt auf der vorgesehenen anatomischen Landmarke.',
    'near': 'Leicht versetzt, aber noch eindeutig nahe der vorgesehenen Landmarke. Beide Personen verwenden dieselbe Definition.',
    'wrong': 'Deutlich daneben, auf einer anderen Struktur oder außerhalb des Bildes.',
    'missing': 'Kein Modellpunkt für eine im Bild beurteilbare Landmarke vorhanden.',
    'unassessable': 'Die Landmarke ist verdeckt oder im Bild nicht zuverlässig lokalisierbar. Geht nicht in die vier Fehleranteile ein.',
}

RATING_FIELDS = ['dataset_id', 'user', 'item_id', 'frame_id', 'pair_id', 'camera', 'video_name',
                 'source_video', 'original_frame_index', 'bodypart', 'model_x', 'model_y',
                 'likelihood', 'assessable', 'rating', 'comment', 'updated_utc']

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

def load_dataset(folder):
    dataset = read_json(folder / 'dataset.json')
    payload = {key: value for key, value in dataset.items() if key != 'dataset_id'}
    if json_hash(payload) != dataset['dataset_id']:
        raise ValueError('dataset.json wurde nach der Vorbereitung verändert. Bewertung nicht sicher zuordenbar.')
    if not dataset['frames'] or not dataset['labels']:
        raise ValueError('Die Sammlung enthält keine Frames oder Landmarken.')
    return dataset

def item_table(dataset):
    return {f"{frame['id']}:{point['bodypart']}": (frame, point)
            for frame in dataset['frames'] for point in frame['points']}

def check_user(user):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}', user):
        raise ValueError('Benutzername: 1–40 Buchstaben/Ziffern, Bindestrich oder Unterstrich.')
    return user.lower()

def read_ratings(path, dataset, expected_user=None):
    if not path.exists():
        return {}
    items, result, users = item_table(dataset), {}, set()
    for row in read_csv(path):
        if row['dataset_id'] != dataset['dataset_id']:
            raise ValueError(f'Bewertung gehört zu einer anderen Bild-/Modellsammlung: {path.name}')
        user = check_user(row['user'])
        users.add(user)
        if expected_user and user != expected_user:
            raise ValueError(f'Falscher Bewerter in {path.name}')
        key = row['item_id']
        if key not in items or key in result:
            raise ValueError(f'Unbekannter oder doppelter Bewertungseintrag: {key}')
        if row['assessable'] != 'true':
            raise ValueError('Ungültige Beurteilbarkeit in Bewertungsdatei.')
        if (row['assessable'] == 'true' and row['rating'] not in RATINGS
                or row['assessable'] == 'false' and row['rating'] != ''):
            raise ValueError('Bewertung/Beurteilbarkeit in CSV passen nicht zusammen.')
        frame, point = items[key]
        if (row['frame_id'] != frame['id'] or row['bodypart'] != point['bodypart']
                or integer(row['original_frame_index']) != frame['original_frame_index']):
            raise ValueError('Geänderte Frame-/Landmarken-Zuordnung in Bewertungsdatei.')
        result[key] = row
    if len(users) > 1:
        raise ValueError(f'Mehrere Bewerter in einer Datei: {path}')
    return result

class RatingStore:
    def __init__(self, folder, dataset, user):
        self.folder, self.dataset, self.user = folder, dataset, check_user(user)
        self.review_min_likelihood = None
        self.items = item_table(dataset)
        self.path = folder / 'ratings' / f'{self.user}.csv'
        self.path.parent.mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.rows = read_ratings(self.path, dataset, self.user)
        if not self.path.exists():
            write_csv(self.path, [], RATING_FIELDS)
        self.version = sha256(self.path)

    def public(self):
        return {'version': self.version, 'ratings': {
            key: {'rating': row['rating'], 'assessable': row['assessable'] == 'true',
                  'comment': row['comment']} for key, row in self.rows.items()}}

    def update(self, body):
        with self.lock:
            if body.get('version') != self.version or sha256(self.path) != self.version:
                raise RuntimeError('Bewertungsdatei wurde zwischenzeitlich geändert. Seite neu laden.')
            key = body.get('item_id')
            if key not in self.items:
                raise ValueError('Unbekannter Bewertungspunkt.')
            point = self.items[key][1]
            cutoff = self.review_min_likelihood
            likelihood = finite(point.get('likelihood'))
            if cutoff is not None and (not point.get('inside_image')
                    or finite(point.get('x')) is None or finite(point.get('y')) is None
                    or likelihood is None or likelihood < cutoff):
                raise ValueError('Dieser Punkt liegt außerhalb des Review-Filters.')
            row_copy = dict(self.rows)
            if body.get('clear') is True:
                row_copy.pop(key, None)
            else:
                assessable, rating = body.get('assessable'), body.get('rating')
                if assessable is not True:
                    raise ValueError('Beurteilbarkeit fehlt.')
                if assessable and rating not in RATINGS or not assessable and rating not in ('', None):
                    raise ValueError('Ungültige Bewertung.')
                comment = str(body.get('comment', ''))[:2000]
                frame, point = self.items[key]
                row_copy[key] = dict(zip(RATING_FIELDS, [
                    self.dataset['dataset_id'], self.user, key, frame['id'], frame['pair_id'],
                    frame['camera'], frame['video_name'], frame['source_video'],
                    frame['original_frame_index'], point['bodypart'], point['x'], point['y'],
                    point['likelihood'], 'true' if assessable else 'false', rating or '', comment,
                    datetime.now(timezone.utc).isoformat()]))
            write_csv(self.path, [row_copy[key] for key in sorted(row_copy)], RATING_FIELDS)
            self.rows, self.version = row_copy, sha256(self.path)
            return self.public()

class UserLock:
    """OS releases the lock automatically after exit/crash; no stale PID guessing."""
    def __init__(self, path):
        path.parent.mkdir(exist_ok=True)
        self.stream = path.open('a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                self.stream.seek(0)
                self.stream.write(b'0')
                self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise RuntimeError('Für diesen Bewerter läuft bereits eine Instanz. Anderen Benutzer verwenden.') from exc

    def close(self):
        self.stream.close()

def make_server(folder, dataset, store, port):
    token = secrets.token_urlsafe(24)
    image_paths = {frame['id']: folder / frame['image'] for frame in dataset['frames']}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, content, content_type='application/json; charset=utf-8', status=200):
            if not isinstance(content, bytes):
                content = content.encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                self.send(APP_HTML, 'text/html; charset=utf-8')
            elif path == '/api/data':
                with store.lock:
                    self.send(json.dumps({'dataset': dataset, 'user': store.user,
                                          'token': token, 'review_min_likelihood': store.review_min_likelihood, **store.public()}, ensure_ascii=False))
            elif path.startswith('/image/') and path[7:] in image_paths:
                try:
                    self.send(image_paths[path[7:]].read_bytes(), 'image/png')
                except OSError:
                    self.send('{"error":"Bilddatei fehlt"}', status=404)
            else:
                self.send('{"error":"Nicht gefunden"}', status=404)

        def do_POST(self):
            if self.path != '/api/rating' or self.headers.get('X-Review-Token') != token:
                self.send('{"error":"Ungültige Anfrage"}', status=403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 20000:
                    raise ValueError('Ungültige Anfragelänge.')
                body = json.loads(self.rfile.read(size))
                self.send(json.dumps(store.update(body), ensure_ascii=False))
            except RuntimeError as exc:
                self.send(json.dumps({'error': str(exc)}), status=409)
            except (ValueError, KeyError, TypeError) as exc:
                self.send(json.dumps({'error': str(exc)}), status=400)
            except Exception as exc:
                self.send(json.dumps({'error': f'Speichern fehlgeschlagen: {exc}'}), status=500)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)

def review(args):
    folder = dataset_folder(args)
    dataset = load_dataset(folder)
    cutoff = args.min_likelihood
    if cutoff is not None:
        if not math.isfinite(cutoff) or not 0 <= cutoff <= 1:
            raise ValueError('min-likelihood muss zwischen 0 und 1 liegen.')
        if dataset['model']['snapshot'] != args.snapshot:
            raise ValueError(f"Falscher Snapshot: erwartet {args.snapshot}, Sammlung enthält {dataset['model']['snapshot']}.")
        print(f"REVIEW: Snapshot {args.snapshot}; sichtbare Punkte mit Likelihood >= {cutoff}", flush=True)
    user = check_user(args.user)
    lock = UserLock(folder / 'ratings' / f'{user}.lock')
    try:
        for frame in dataset['frames']:
            image = folder / frame['image']
            if not image.is_file() or sha256(image) != frame['image_sha256']:
                raise ValueError(f'Bild fehlt oder wurde geändert: {image}')
        store = RatingStore(folder, dataset, user)
        store.review_min_likelihood = cutoff
        server = make_server(folder, dataset, store, args.port)
        url = f'http://127.0.0.1:{server.server_port}'
        print(f'Bewerter: {user}\nBewertungen: {store.path}\nIM BROWSER ÖFFNEN: {url}', flush=True)
        print('Browser auf demselben Rechner / innerhalb der Guacamole-Sitzung öffnen. '
              'Beenden: Strg+C. Bewertungen sind nach jedem Klick gespeichert.', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever(poll_interval=0.3)
        finally:
            server.server_close()
    finally:
        lock.close()

APP_HTML = r'''<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Posepunkte bewerten</title>
<style>
:root{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#203346;background:#f2f5f8;font-size:14px}
*{box-sizing:border-box}body{margin:0}button,select,input,textarea{font:inherit}button{cursor:pointer;border:1px solid #cbd6df;border-radius:7px;background:white;color:inherit;padding:9px 12px}button:hover{background:#edf4fa}button:disabled{opacity:.45;cursor:wait}button:focus-visible,select:focus-visible{outline:3px solid #24a5a7;outline-offset:2px}
header{height:68px;display:flex;align-items:center;justify-content:space-between;gap:15px;padding:10px 22px;background:#fff;border-bottom:1px solid #dae2e9}h1{font-size:19px;margin:0 0 3px}.muted{color:#65778a;font-size:12px}.badge{background:#e6f3f3;color:#15666a;padding:8px 12px;border-radius:8px;font-weight:650}
.progress{width:270px;text-align:right}.progress progress{width:100%;height:8px;accent-color:#238588}.toolbar{padding:10px 18px;display:flex;align-items:center;gap:9px;background:#f9fbfc;border-bottom:1px solid #dce4ec}.toolbar select{min-width:0;flex:1;max-width:680px;padding:8px;border:1px solid #cbd6df;border-radius:7px}.toolbar button{white-space:nowrap}.workspace{display:grid;grid-template-columns:minmax(420px,1fr) 366px;gap:14px;padding:14px;height:calc(100vh - 166px);min-height:550px}
.viewer{min-width:0;display:flex;flex-direction:column;background:#101d2b;border-radius:10px;overflow:hidden}.canvas-wrap{position:relative;flex:1;min-height:330px;overflow:hidden}canvas{display:block;width:100%;height:100%;touch-action:none;cursor:crosshair}.viewtools{background:#1b2c3c;color:#d9e5ef;display:flex;align-items:center;gap:12px;padding:10px 14px;flex-wrap:wrap;font-size:12px}.viewtools button{padding:5px 8px;background:#263d50;color:white;border-color:#455767}.viewtools label{display:flex;align-items:center;gap:4px}.view-caption{padding:10px 14px;color:#9cb3c7;font-size:12px;line-height:1.5;overflow-wrap:anywhere}
aside{display:flex;flex-direction:column;min-height:0;gap:10px}.panel{background:white;border:1px solid #dce4ec;border-radius:10px;padding:14px}.label-title{display:flex;align-items:center;gap:9px;margin:0 0 6px;font-size:18px;overflow-wrap:anywhere}.dot{width:12px;height:12px;border-radius:50%;display:inline-block;flex-shrink:0}.ratings{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:14px 0 8px}.ratings button{text-align:left;font-weight:650;min-height:46px}.ratings small{float:right;color:#617286;font-weight:normal}.ratings button.chosen{border:2px solid #24868a;background:#eaf7f6}.secondary{width:100%;text-align:left;padding:8px;font-size:12px;background:#f6f8fb}.secondary.chosen{background:#e6edf7;border-color:#6d85a1}.status{min-height:22px;margin-top:8px;font-size:12px;color:#266d62}.status.error{color:#b23030;font-weight:600}.status.saving{color:#71612a}.point-list{flex:1;overflow:auto;min-height:100px;padding:7px}.point-list button{width:100%;display:flex;align-items:center;gap:8px;border:0;border-radius:5px;margin:2px 0;padding:7px 8px;text-align:left;font-size:12px}.point-list button.active{background:#e6f2f3;color:#15686c;font-weight:700;box-shadow:inset 3px 0 #25878a}.point-list .number{color:#7b8fa1;width:17px;text-align:right}.point-list .label{flex:1}.state{font-size:11px;color:#587082}.state[data-state=wrong]{color:#ad433b}.state[data-state=correct]{color:#237a54}.state[data-state=near]{color:#97751c}.state[data-state=missing]{color:#885e96}
details{font-size:12px;line-height:1.5}summary{cursor:pointer;font-weight:600}details p{margin:8px 0}textarea{width:100%;resize:vertical;min-height:44px;margin-top:8px;border:1px solid #cbd6df;border-radius:5px;padding:7px}.comment-actions{display:flex;gap:7px;margin-top:6px}.comment-actions button{padding:5px 8px;font-size:11px}.legend{margin:7px 0;color:#64788a;font-size:11px}.footer{height:34px;padding:6px 20px;color:#657b8f;font-size:12px}#fatal{display:none;padding:25px;color:#a02727;background:#fff3f3}kbd{font:11px system-ui;border:1px solid #c6d2dc;border-radius:3px;padding:1px 4px;background:white;color:#385268}
@media(max-width:950px){.workspace{grid-template-columns:minmax(300px,1fr) 310px}.progress{width:170px}.toolbar{flex-wrap:wrap}header{padding:10px}.workspace{padding:8px;gap:8px}.panel{padding:10px}}@media(max-width:650px){.workspace{display:flex;flex-direction:column;height:auto}.viewer{height:60vh}aside{height:650px}.progress{display:none}.toolbar select{order:3;flex-basis:100%;max-width:none}.footer{height:auto}}
</style></head><body>
<header><div><h1>Posepunkte bewerten</h1><div class="muted" id="model">Sammlung wird geladen …</div></div><div class="badge" id="user"></div><div class="progress"><div id="progressText"></div><progress id="progressBar" value="0" max="1"></progress></div></header>
<div id="fatal"></div>
<nav class="toolbar"><button id="prevFrame" title="Taste P">← Frame</button><select id="frameSelect" aria-label="Frame auswählen"></select><button id="nextFrame" title="Taste N">Frame →</button><button id="nextOpen">Nächster offener Punkt</button></nav>
<main class="workspace"><section class="viewer"><div class="canvas-wrap" id="wrap"><canvas id="canvas" aria-label="Mausbild mit Modellpunkten"></canvas></div><div class="viewtools"><button id="fit">Bild einpassen</button><label><input type="checkbox" id="allPoints" checked> Alle angezeigten Punkte</label><label><input type="checkbox" id="names"> Namen</label><label><input type="checkbox" id="hide"> Originalbild</label><span>Mausrad: Zoom · Ziehen: Verschieben</span></div><div class="view-caption" id="caption"></div></section>
<aside><section class="panel"><h2 class="label-title"><span class="dot" id="selectedColor"></span><span id="labelName">…</span></h2><div class="muted" id="pointInfo"></div><div class="ratings"><button data-rating="correct">Stimmt <small>1</small></button><button data-rating="near">Nah dran <small>2</small></button><button data-rating="wrong">Falsch <small>3</small></button></div><div class="status" id="status" role="status" aria-live="polite">Jede Bewertung wird sofort gespeichert.</div><details id="commentDetail"><summary>Kommentar / Bewertung ändern</summary><textarea id="comment" maxlength="2000" placeholder="Optionaler Kommentar zur aktuellen Landmarke"></textarea><div class="comment-actions"><button id="saveComment">Kommentar speichern</button><button id="clear">Bewertung zurücksetzen</button></div></details></section>
<section class="panel point-list" id="pointList" aria-label="Landmarken"></section>
<section class="panel"><details><summary>Bewertungsregeln & Tasten</summary><div id="rules"></div><p id="filterRule">Die Anzeige richtet sich nach dem gewählten Likelihood-Filter. Nicht angezeigte Landmarken werden in Phase 2 beurteilt.</p><p><kbd>1</kbd>–<kbd>3</kbd> Bewertung<br><kbd>←</kbd><kbd>→</kbd> Landmarke · <kbd>N</kbd><kbd>P</kbd> Frame</p><p>Die Einträge der anderen Person werden hier nicht angezeigt.</p></details></section></aside></main><footer class="footer">Bewertet werden einzelne Landmarken. Nach dem Speichern springt die Ansicht zum nächsten offenen Punkt.</footer>
<script>
'use strict';
const $=id=>document.getElementById(id), canvas=$('canvas'), ctx=canvas.getContext('2d');
const title={correct:'Stimmt',near:'Nah dran',wrong:'Falsch'};
let data=null,ratings={},version='',token='',fi=0,li=0,busy=false,image=null,imageId='',ready=false;
let scale=1,tx=0,ty=0,cw=1,ch=1,drag=null;
function key(f=fi,l=li){return data.frames[f].id+':'+data.labels[l]}
function current(){return ratings[key()]}
function notice(text,kind=''){ $('status').textContent=text;$('status').className='status '+kind; }
function dirty(){return $('comment').value!==(current()?.comment||'')}
function leave(){return !busy && (!dirty() || confirm('Der Kommentar ist noch nicht gespeichert. Trotzdem wechseln?'))}
function updateControls(){document.querySelectorAll('[data-rating],#clear,#saveComment').forEach(b=>b.disabled=busy||!ready);$('saveComment').disabled=busy||!ready||!current();}
function fit(){if(!image)return;scale=Math.min(cw/image.width,ch/image.height)*.94;tx=(cw-image.width*scale)/2;ty=(ch-image.height*scale)/2;draw()}
function resize(){const r=$('wrap').getBoundingClientRect();cw=r.width;ch=r.height;const d=window.devicePixelRatio||1;canvas.width=Math.round(cw*d);canvas.height=Math.round(ch*d);fit()}
function draw(){const d=window.devicePixelRatio||1;ctx.setTransform(d,0,0,d,0,0);ctx.fillStyle='#101d2b';ctx.fillRect(0,0,cw,ch);if(!image)return;ctx.save();ctx.translate(tx,ty);ctx.scale(scale,scale);ctx.drawImage(image,0,0);ctx.restore();if($('hide').checked)return;
 data.frames[fi].points.forEach((p,i)=>{if(!eligible(fi,i)||!p.inside_image||(!$('allPoints').checked&&i!==li))return;let x=tx+p.x*scale,y=ty+p.y*scale;if(x<0||x>cw||y<0||y>ch)return;ctx.fillStyle=data.colors[i];ctx.beginPath();ctx.arc(x,y,i===li?4:3,0,2*Math.PI);ctx.fill();if(i===li){ctx.strokeStyle=data.colors[i];ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(x,y,9,0,2*Math.PI);ctx.stroke()}ctx.font=(i===li?'bold ':'')+'12px system-ui';ctx.fillText($('names').checked?(i+1)+' '+p.bodypart:String(i+1),x+11,y-7)});
}
function loadImage(){const f=data.frames[fi];if(imageId===f.id&&image){draw();return}ready=false;image=null;imageId=f.id;updateControls();draw();const img=new Image();const wanted=f.id;img.onload=()=>{if(imageId!==wanted)return;image=img;ready=true;fit();updateControls()};img.onerror=()=>{if(imageId===wanted){ready=false;notice('Bild konnte nicht geladen werden. Nicht bewerten; Seite neu laden.','error');updateControls()}};img.src='/image/'+f.id;}
function render(){const f=data.frames[fi],p=f.points[li],r=current();$('frameSelect').value=String(fi);$('labelName').textContent=(li+1)+'. '+p.bodypart;$('selectedColor').style.background=data.colors[li];$('pointInfo').textContent=p.x===null||p.y===null?'Kein endlicher Modellpunkt':(p.inside_image?'Modellpunkt':'Punkt außerhalb des Bildes')+' · x '+p.x.toFixed(1)+' / y '+p.y.toFixed(1);$('caption').textContent=f.video_name+' · Originalframe '+f.original_frame_index+' · Kamera '+f.camera+' · Bild '+(fi+1)+'/'+data.frames.length;
 $('comment').value=r?.comment||'';document.querySelectorAll('[data-rating]').forEach(b=>b.classList.toggle('chosen',r?.assessable&&r.rating===b.dataset.rating));
 $('pointList').replaceChildren();data.labels.forEach((name,i)=>{const button=document.createElement('button');button.type='button';button.className=i===li?'active':'';const number=document.createElement('span');number.className='number';number.textContent=i+1;const dot=document.createElement('span');dot.className='dot';dot.style.background=data.colors[i];const label=document.createElement('span');label.className='label';label.textContent=name;const state=document.createElement('span');state.className='state';const rr=ratings[key(fi,i)];state.textContent=rr?(rr.assessable?title[rr.rating]:'n. beurt.'):'offen';state.dataset.state=rr?.rating||'';button.append(number,dot,label,state);button.onclick=()=>{if(leave()){li=i;render()}};$('pointList').append(button)});
 const count=Object.keys(ratings).length,total=data.frames.length*data.labels.length;$('progressText').textContent=count+' / '+total+' Punkte bewertet';$('progressBar').max=total;$('progressBar').value=count;loadImage();updateControls();draw();
}
function nextOpen(startAfter=true,check=true){if(check&&!leave())return;const n=data.labels.length,total=data.frames.length*n,start=fi*n+li;for(let s=startAfter?1:0;s<(startAfter?total+1:total);s++){const at=(start+s)%total;const f=Math.floor(at/n),l=at%n;if(!ratings[key(f,l)]){fi=f;li=l;render();return}}notice('Alle Punkte sind bewertet. Die Datei ist gespeichert.');}
function movePoint(delta){if(!leave())return;const n=data.labels.length,total=data.frames.length*n,at=(fi*n+li+delta+total)%total;fi=Math.floor(at/n);li=at%n;render()}
function moveFrame(delta){if(!leave())return;fi=(fi+delta+data.frames.length)%data.frames.length;const open=data.labels.findIndex((_,l)=>!ratings[key(fi,l)]);li=open<0?0:open;render()}
async function save(rating,assessable=true,advance=true,clear=false){if(busy||!ready||!eligible())return;busy=true;updateControls();notice('Wird gespeichert …','saving');const payload={item_id:key(),rating,assessable,comment:$('comment').value,version,clear};try{const response=await fetch('/api/rating',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':token},body:JSON.stringify(payload)});const body=await response.json();if(!response.ok)throw new Error(body.error||'Speichern fehlgeschlagen');ratings=body.ratings;version=body.version;busy=false;render();notice('Gespeichert · '+new Date().toLocaleTimeString());if(advance)nextOpen(true,false)}catch(error){notice(error.message,'error')}finally{busy=false;updateControls()}}
document.querySelectorAll('[data-rating]').forEach(b=>b.onclick=()=>save(b.dataset.rating));$('clear').onclick=()=>save('',true,false,true);$('saveComment').onclick=()=>{const r=current();if(r)save(r.rating,r.assessable,false)};
$('prevFrame').onclick=()=>moveFrame(-1);$('nextFrame').onclick=()=>moveFrame(1);$('nextOpen').onclick=()=>nextOpen(false);$('frameSelect').onchange=()=>{const next=Number($('frameSelect').value);if(leave()){fi=next;li=0;render()}else $('frameSelect').value=String(fi);$('frameSelect').blur()};$('fit').onclick=fit;['allPoints','names','hide'].forEach(id=>$(id).onchange=()=>{draw();$(id).blur()});
canvas.addEventListener('wheel',event=>{event.preventDefault();if(!image)return;const r=canvas.getBoundingClientRect(),x=event.clientX-r.left,y=event.clientY-r.top;const zoom=Math.max(.05,Math.min(30,scale*Math.exp(-event.deltaY*.0015)));const ratio=zoom/scale;tx=x-(x-tx)*ratio;ty=y-(y-ty)*ratio;scale=zoom;draw()},{passive:false});
canvas.onpointerdown=e=>{if(!ready)return;canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,tx,ty,moved:false}};canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.hypot(dx,dy)>4)drag.moved=true;tx=drag.tx+dx;ty=drag.ty+dy;draw()};canvas.onpointerup=e=>{if(!drag)return;const click=!drag.moved;drag=null;if(click&&!$('hide').checked){const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let best=-1,distance=18;data.frames[fi].points.forEach((p,i)=>{if(!eligible(fi,i)||!p.inside_image||(!$('allPoints').checked&&i!==li))return;const d=Math.hypot(tx+p.x*scale-x,ty+p.y*scale-y);if(d<distance){distance=d;best=i}});if(best>=0&&leave()){li=best;render()}}};canvas.onpointercancel=()=>{drag=null};
document.addEventListener('keydown',e=>{if(!data||e.ctrlKey||e.altKey||e.metaKey||e.repeat||['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;const actions={'1':()=>save('correct'),'2':()=>save('near'),'3':()=>save('wrong'),'ArrowLeft':()=>movePoint(-1),'ArrowRight':()=>movePoint(1),'n':()=>moveFrame(1),'p':()=>moveFrame(-1)};if(actions[e.key]){e.preventDefault();actions[e.key]()}});
window.addEventListener('beforeunload',e=>{if(data&&(busy||dirty())){e.preventDefault();e.returnValue=''}});
new ResizeObserver(resize).observe($('wrap'));
async function init(){try{const response=await fetch('/api/data');if(!response.ok)throw new Error('Sammlung konnte nicht geladen werden');const result=await response.json();data=result.dataset;ratings=result.ratings;version=result.version;token=result.token;$('user').textContent='Bewerter: '+result.user;$('model').textContent='Snapshot '+data.model.snapshot+' · '+data.frames.length+' Frames · '+data.labels.length+' Landmarken';data.frames.forEach((frame,i)=>{const option=document.createElement('option');option.value=i;option.textContent=(i+1)+' · '+frame.video_name+' · Frame '+frame.original_frame_index;$('frameSelect').append(option)});Object.entries(data.protocol).filter(([label])=>Object.prototype.hasOwnProperty.call(title,label)).forEach(([label,rule])=>{const p=document.createElement('p');const b=document.createElement('b');b.textContent=(title[label]||'Nicht beurteilbar')+': ';p.append(b,document.createTextNode(rule));$('rules').append(p)});fi=0;li=0;nextOpen(false,false);render()}catch(error){$('fatal').style.display='block';$('fatal').textContent=error.message;notice(error.message,'error')}}

// REVIEW_LIKELIHOOD_FILTER_V1
let reviewMin = null;
function eligible(f=fi,l=li){
 if(!data || !data.frames[f] || l<0 || l>=data.labels.length)return false;
 if(reviewMin===null)return true;
 const p=data.frames[f].points[l];
 return !!p && p.inside_image && Number.isFinite(p.x) && Number.isFinite(p.y)
  && Number.isFinite(p.likelihood) && p.likelihood>=reviewMin;
}
function visibleLabels(f=fi){return data.labels.map((_,i)=>i).filter(i=>eligible(f,i))}
function current(){return li<0?undefined:ratings[key()]}
function updateControls(){
 const disabled=busy||!ready||!eligible();
 document.querySelectorAll('[data-rating],#clear,#saveComment').forEach(b=>b.disabled=disabled);
 $('saveComment').disabled=disabled||!current();
 $('comment').disabled=disabled;
}
function render(){
 const f=data.frames[fi],ids=visibleLabels();
 if(!eligible())li=ids.find(i=>!ratings[key(fi,i)])??ids[0]??-1;
 const p=li<0?null:f.points[li],r=current();
 $('frameSelect').value=String(fi);
 $('labelName').textContent=p?(li+1)+'. '+p.bodypart:'Keine Punkte ab dem Grenzwert';
 $('selectedColor').style.background=p?data.colors[li]:'transparent';
 $('pointInfo').textContent=p?
  ((p.inside_image?'Modellpunkt':'Punkt außerhalb des Bildes')+
   ' · Likelihood '+(Number.isFinite(p.likelihood)?p.likelihood.toFixed(3):'–')+
   ' · x '+(Number.isFinite(p.x)?p.x.toFixed(1):'–')+
   ' / y '+(Number.isFinite(p.y)?p.y.toFixed(1):'–')):
  'In diesem Bild gibt es keinen sichtbaren Punkt zur Bewertung.';
 $('caption').textContent=f.video_name+' · Originalframe '+f.original_frame_index+
  ' · Kamera '+f.camera+' · Bild '+(fi+1)+'/'+data.frames.length+' · '+ids.length+' Punkte';
 $('comment').value=r?.comment||'';
 document.querySelectorAll('[data-rating]').forEach(b=>b.classList.toggle('chosen',!!r?.assessable&&r.rating===b.dataset.rating));
 
 $('pointList').replaceChildren();
 ids.forEach(i=>{
  const b=document.createElement('button');b.type='button';b.className=i===li?'active':'';
  const n=document.createElement('span');n.className='number';n.textContent=i+1;
  const dot=document.createElement('span');dot.className='dot';dot.style.background=data.colors[i];
  const label=document.createElement('span');label.className='label';label.textContent=data.labels[i];
  const state=document.createElement('span');state.className='state';const rr=ratings[key(fi,i)];
  state.textContent=rr?(rr.assessable?title[rr.rating]:'n. beurt.'):'offen';state.dataset.state=rr?.rating||'';
  b.append(n,dot,label,state);b.onclick=()=>{if(leave()){li=i;render()}};$('pointList').append(b);
 });
 let total=0,count=0;
 data.frames.forEach((_,f)=>visibleLabels(f).forEach(l=>{total++;if(ratings[key(f,l)])count++}));
 $('progressText').textContent=count+' / '+total+' Punkte bewertet';
 $('progressBar').max=Math.max(1,total);$('progressBar').value=count;
 loadImage();updateControls();draw();
}
function nextOpen(startAfter=true,check=true){
 if(check&&!leave())return;
 const n=data.labels.length,total=data.frames.length*n,start=fi*n+Math.max(li,0);
 for(let s=startAfter?1:0;s<(startAfter?total+1:total);s++){
  const at=(start+s)%total,f=Math.floor(at/n),l=at%n;
  if(eligible(f,l)&&!ratings[key(f,l)]){fi=f;li=l;render();return}
 }
 render();notice('Keine offenen Punkte im gewählten Filter. Bewertungen sind gespeichert.');
}
function movePoint(delta){
 if(!leave())return;
 const n=data.labels.length,total=data.frames.length*n,start=fi*n+(li<0?(delta>0?-1:n):li);
 for(let s=1;s<=total;s++){
  const at=((start+delta*s)%total+total)%total,f=Math.floor(at/n),l=at%n;
  if(eligible(f,l)){fi=f;li=l;render();return}
 }
 render();notice('Keine Punkte im gewählten Filter.');
}
function moveFrame(delta){
 if(!leave())return;fi=(fi+delta+data.frames.length)%data.frames.length;li=-1;render();
}
async function init(){try{
 const response=await fetch('/api/data');if(!response.ok)throw new Error('Sammlung konnte nicht geladen werden');
 const result=await response.json();data=result.dataset;ratings=result.ratings;version=result.version;token=result.token;
 reviewMin=result.review_min_likelihood??null;
 if(reviewMin!==null&&(!Number.isFinite(reviewMin)||reviewMin<0||reviewMin>1))throw new Error('Ungültiger Likelihood-Filter');
 $('user').textContent='Bewerter: '+result.user;
 $('model').textContent='Snapshot '+data.model.snapshot+' · '+data.frames.length+' Frames · '+
  (reviewMin===null?'Alle Vorhersagen':'Sichtbare Punkte mit Likelihood ≥ '+reviewMin);
 data.frames.forEach((frame,i)=>{
  const option=document.createElement('option');option.value=i;
  option.textContent=(i+1)+' · '+frame.video_name+' · Frame '+frame.original_frame_index+' · '+visibleLabels(i).length+' Punkte';
  $('frameSelect').append(option);
 });
 Object.entries(data.protocol).filter(([label])=>Object.prototype.hasOwnProperty.call(title,label)).forEach(([label,rule])=>{
  const p=document.createElement('p'),b=document.createElement('b');b.textContent=(title[label]||'Nicht beurteilbar')+': ';
  p.append(b,document.createTextNode(rule));$('rules').append(p);
 });
 $('filterRule').textContent=reviewMin===null?
  'Alle Vorhersagen werden zur Bewertung angeboten.':
  'Nur sichtbare Modellpunkte mit Likelihood ≥ '+reviewMin+' werden angezeigt, angesteuert und gezählt. Ausgeblendete Punkte werden nicht automatisch bewertet.';
 fi=0;li=-1;nextOpen(false,false);
}catch(error){$('fatal').style.display='block';$('fatal').textContent=error.message;notice(error.message,'error')}}

init();
</script></body></html>'''


def dataset_folder(args):
    return args.dataset.expanduser().resolve()


def main():
    parser = argparse.ArgumentParser(
        description="DeepLabCut localization review"
    )

    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")

    args = parser.parse_args()

    dataset = load_dataset(dataset_folder(args))

    args.snapshot = dataset["model"]["snapshot"]
    args.min_likelihood = dataset["pcutoff"]

    try:
        review(args)
    except KeyboardInterrupt:
        print("\nReview closed.")


if __name__ == "__main__":
    main()


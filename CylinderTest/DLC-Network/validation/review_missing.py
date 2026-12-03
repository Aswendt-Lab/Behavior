#!/usr/bin/env python3
"""Zweiter Durchgang: im ersten Review ausgeblendete DLC-Landmarken beurteilen.

Nutzt dataset.json und Originalbilder der vorhandenen Sammlung; keine neue
Modellanalyse. Standard: Snapshot 6200, pcutoff 0.5, Sammlung ohne MN.
Start: python review_missing_points.py --user bewerter1 --dataset /pfad/zur/Sammlung
Speichert getrennt in ratings_missing/pcutoff_0.5/<benutzer>.csv.
Nur Python-Standardbibliothek erforderlich. Das bisherige Review bleibt unverändert.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import secrets
import sys
import tempfile
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


MODE = 'missing_visibility_v1'
RATINGS = {
    'visible_missed': 'Sichtbar, aber übersehen',
    'not_visible': 'Nicht sichtbar / verdeckt',
    'unclear': 'Unklar / nicht beurteilbar',
}
FIELDS = [
    'dataset_id', 'review_id', 'review_mode', 'snapshot', 'min_likelihood',
    'user', 'item_id', 'frame_id', 'pair_id', 'camera', 'video_name',
    'source_video', 'original_frame_index', 'bodypart', 'exclusion_reason',
    'model_x', 'model_y', 'likelihood', 'rating', 'comment', 'updated_utc',
]


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode('utf-8')).hexdigest()


def finite(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def missing_reason(point, cutoff):
    """Exact complement of the existing in-image, finite, >= cutoff filter."""
    if point is None:
        return 'no_prediction_record'
    reasons = []
    if finite(point.get('x')) is None or finite(point.get('y')) is None:
        reasons.append('missing_coordinates')
    elif not point.get('inside_image'):
        reasons.append('outside_image')
    likelihood = finite(point.get('likelihood'))
    if likelihood is None:
        reasons.append('missing_likelihood')
    elif likelihood < cutoff:
        reasons.append('below_cutoff')
    return '|'.join(reasons)


def check_user(user):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}', user):
        raise ValueError('Benutzername: 1–40 Buchstaben/Ziffern, Bindestrich oder Unterstrich.')
    return user.lower()


def atomic_csv(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as handle:
            handle.write(stream.getvalue())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class UserLock:
    def __init__(self, path):
        self.stream = path.open('a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                self.stream.write(b'0')
                self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise RuntimeError('Der zweite Durchgang läuft für diesen Benutzer bereits.') from exc

    def close(self):
        self.stream.close()


class Collection:
    def __init__(self, folder, snapshot, cutoff):
        self.folder = Path(folder).expanduser().resolve()
        self.cutoff = float(cutoff)
        if not math.isfinite(self.cutoff) or not 0 <= self.cutoff <= 1:
            raise ValueError('min-likelihood muss zwischen 0 und 1 liegen.')
        self.cutoff_text = str(self.cutoff)
        path = self.folder / 'dataset.json'
        if not path.is_file():
            raise ValueError(f'dataset.json nicht gefunden: {path}')
        self.dataset = json.loads(path.read_text(encoding='utf-8'))
        payload = {k: v for k, v in self.dataset.items() if k != 'dataset_id'}
        self.dataset_id = self.dataset.get('dataset_id')
        if json_hash(payload) != self.dataset_id:
            raise ValueError('dataset.json wurde verändert. Bitte die unveränderte Sammlung verwenden.')
        self.snapshot = self.dataset['model']['snapshot']
        if str(self.snapshot) != str(snapshot):
            raise ValueError(f'Falscher Snapshot: erwartet {snapshot}, Sammlung enthält {self.snapshot}.')
        labels, frames = self.dataset['labels'], self.dataset['frames']
        if not labels or not frames or len(labels) != len(set(labels)):
            raise ValueError('Sammlung enthält keine oder doppelte Landmarken/keine Frames.')
        self.review_id = json_hash({
            'dataset_id': self.dataset_id, 'mode': MODE, 'min_likelihood': self.cutoff,
        })
        self.items, self.frames, self.image_paths = {}, [], {}
        self.accepted_count = 0
        frame_ids = set()
        for frame in frames:
            frame_id = frame['id']
            if frame_id in frame_ids:
                raise ValueError(f'Doppelte Frame-ID: {frame_id}')
            frame_ids.add(frame_id)
            points = {}
            for point in frame['points']:
                name = point['bodypart']
                if name in points or name not in labels:
                    raise ValueError(f'Doppelte/unbekannte Landmarke in {frame_id}: {name}')
                points[name] = point
            selected = []
            for index, name in enumerate(labels):
                point = points.get(name)
                reason = missing_reason(point, self.cutoff)
                if not reason:
                    self.accepted_count += 1
                    continue
                key = f'{frame_id}:{name}'
                if key in self.items:
                    raise ValueError(f'Doppelte Punkt-ID: {key}')
                self.items[key] = (frame, point or {
                    'bodypart': name, 'x': None, 'y': None, 'likelihood': None,
                }, reason)
                selected.append({'item_id': key, 'bodypart': name, 'label_number': index + 1})
            if not selected:
                continue
            image = (self.folder / frame['image']).resolve()
            if self.folder not in image.parents or not image.is_file():
                raise ValueError(f'Originalbild fehlt oder liegt außerhalb der Sammlung: {image}')
            if sha256(image) != frame['image_sha256']:
                raise ValueError(f'Originalbild wurde verändert: {image}')
            self.image_paths[frame_id] = image
            self.frames.append({
                'id': frame_id, 'video_name': frame['video_name'], 'camera': frame['camera'],
                'original_frame_index': frame['original_frame_index'], 'items': selected,
            })
        self.output = self.folder / 'ratings_missing' / f'pcutoff_{self.cutoff_text}'

    def public(self):
        return {'snapshot': self.snapshot, 'cutoff': self.cutoff, 'frames': self.frames,
                'dataset_id': self.dataset_id, 'review_id': self.review_id}


class RatingStore:
    def __init__(self, collection, user):
        self.collection, self.user = collection, check_user(user)
        self.path = collection.output / f'{self.user}.csv'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.rows = {}
        if self.path.exists():
            with self.path.open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != FIELDS:
                    raise ValueError(f'Unerwartetes CSV-Format: {self.path}')
                for row in reader:
                    key = row['item_id']
                    if key in self.rows or key not in collection.items:
                        raise ValueError(f'Unbekannter/doppelter Eintrag in {self.path}: {key}')
                    expected = self.make_row(key, row['rating'], row['comment'], row['updated_utc'])
                    if row['rating'] not in RATINGS or any(
                        row[field] != str('' if expected[field] is None else expected[field])
                        for field in FIELDS
                    ):
                        raise ValueError(f'Bewertung passt nicht zu Benutzer, Modell oder Schwelle: {self.path}')
                    self.rows[key] = row
        else:
            atomic_csv(self.path, [])
        self.version = sha256(self.path)

    def make_row(self, key, rating, comment, updated=None):
        c = self.collection
        frame, point, reason = c.items[key]
        return dict(zip(FIELDS, [
            c.dataset_id, c.review_id, MODE, c.snapshot, c.cutoff_text, self.user, key,
            frame['id'], frame['pair_id'], frame['camera'], frame['video_name'],
            frame['source_video'], frame['original_frame_index'], point['bodypart'], reason,
            point.get('x'), point.get('y'), point.get('likelihood'), rating, comment,
            updated or datetime.now(timezone.utc).isoformat(),
        ]))

    def public(self):
        return {'version': self.version, 'ratings': {
            key: {'rating': row['rating'], 'comment': row['comment']}
            for key, row in self.rows.items()
        }}

    def update(self, body):
        with self.lock:
            if not isinstance(body, dict):
                raise ValueError('Ungültige Anfrage.')
            if body.get('version') != self.version or sha256(self.path) != self.version:
                raise RuntimeError('Bewertungsdatei wurde geändert. Seite neu laden, dann erneut bewerten.')
            key = body.get('item_id')
            if not isinstance(key, str) or key not in self.collection.items:
                raise ValueError('Dieser Punkt gehört nicht zum zweiten Durchgang.')
            rows = dict(self.rows)
            if body.get('clear') is True:
                rows.pop(key, None)
            else:
                rating = body.get('rating')
                if not isinstance(rating, str) or rating not in RATINGS:
                    raise ValueError('Ungültige Bewertung.')
                comment = body.get('comment', '')
                if not isinstance(comment, str) or len(comment) > 2000:
                    raise ValueError('Kommentar muss Text mit höchstens 2000 Zeichen sein.')
                rows[key] = self.make_row(key, rating, comment)
            atomic_csv(self.path, [rows[key] for key in sorted(rows)])
            self.rows, self.version = rows, sha256(self.path)
            return self.public()


def make_server(collection, store, port=0):
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, value, status=200, mime='application/json; charset=utf-8'):
            if not isinstance(value, (bytes, str)):
                value = json.dumps(value, ensure_ascii=False, allow_nan=False)
            if isinstance(value, str):
                value = value.encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(value)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(value)

        def valid_host(self):
            port = self.server.server_port
            return self.headers.get('Host') in (f'127.0.0.1:{port}', f'localhost:{port}')

        def do_GET(self):
            if not self.valid_host():
                self.send({'error': 'Bitte die lokale Browseradresse aus dem Terminal verwenden.'}, 403)
                return
            path = urlparse(self.path).path
            if path == '/':
                self.send(HTML, mime='text/html; charset=utf-8')
            elif path == '/api/data':
                with store.lock:
                    self.send({'collection': collection.public(), 'user': store.user,
                               'token': token, **store.public()})
            elif path.startswith('/image/'):
                image = collection.image_paths.get(unquote(path[7:]))
                if image is None:
                    self.send({'error': 'Unbekanntes Bild.'}, 404)
                    return
                try:
                    self.send(image.read_bytes(), mime='image/png')
                except OSError:
                    self.send({'error': 'Bilddatei fehlt.'}, 404)
            else:
                self.send({'error': 'Nicht gefunden.'}, 404)

        def do_POST(self):
            if (not self.valid_host() or self.path != '/api/rating'
                    or self.headers.get('X-Review-Token') != token):
                self.send({'error': 'Ungültige Anfrage.'}, 403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 20000:
                    raise ValueError('Ungültige Anfragelänge.')
                body = json.loads(self.rfile.read(size))
                self.send(store.update(body))
            except RuntimeError as exc:
                self.send({'error': str(exc)}, 409)
            except (ValueError, TypeError, KeyError) as exc:
                self.send({'error': str(exc)}, 400)
            except Exception as exc:
                self.send({'error': f'Speichern fehlgeschlagen: {exc}'}, 500)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


HTML = r'''<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Zweiter Durchgang · Fehlende Punkte</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f7;color:#203346;font:14px system-ui,sans-serif}button,select,textarea{font:inherit}button{cursor:pointer;padding:10px 12px;border:1px solid #c6d1dc;border-radius:7px;color:inherit;background:white}button:hover{background:#edf5f6}button:disabled{opacity:.45;cursor:default}button:focus-visible,select:focus-visible{outline:3px solid #238e91;outline-offset:2px}header{background:white;border-bottom:1px solid #dbe3ea;padding:16px 20px;display:flex;gap:20px;align-items:center;justify-content:space-between}h1{font-size:20px;margin:0 0 4px}.muted{font-size:12px;color:#66798a}.badge{background:#e4f2f0;color:#1b6e69;padding:9px 12px;border-radius:8px}.progress{min-width:210px;font-size:12px}progress{width:100%;accent-color:#20847d}.toolbar{padding:10px 16px;display:flex;gap:8px}select{flex:1;min-width:0;border:1px solid #c6d1dc;border-radius:7px;padding:8px;background:white}.workspace{padding:0 16px 16px;display:grid;grid-template-columns:minmax(350px,1fr) 350px;gap:14px;height:calc(100vh - 155px);min-height:570px}.viewer{display:flex;flex-direction:column;background:#101d2b;border-radius:10px;overflow:hidden;min-width:0}.wrap{flex:1;min-height:300px;position:relative}canvas{width:100%;height:100%;display:block;touch-action:none;cursor:grab}.caption,.viewtools{padding:10px 14px;color:#b3c4d3;font-size:12px}.viewtools{display:flex;align-items:center;gap:12px;background:#1b2b3b}.viewtools button{padding:6px 9px}.caption{overflow-wrap:anywhere}aside{min-height:0;display:flex;flex-direction:column;gap:12px}.panel{background:white;border:1px solid #dbe3ea;border-radius:10px;padding:15px}h2{font-size:20px;margin:3px 0 9px;overflow-wrap:anywhere}.question{line-height:1.5;margin:8px 0 12px}.ratings{display:grid;gap:8px}.ratings button{text-align:left;font-weight:650;line-height:1.35;min-height:48px}.ratings button.chosen{border:2px solid #26897d;background:#e9f7f3}.key{float:right;font-size:12px;color:#698091}.status{font-size:12px;margin:12px 0 4px;min-height:30px;line-height:1.4}.status.error{color:#b32b36;font-weight:650}details{font-size:12px;line-height:1.5}summary{cursor:pointer}textarea{width:100%;padding:8px;margin-top:8px;border:1px solid #cad5df;border-radius:5px;min-height:50px}.actions{display:flex;gap:6px;margin-top:7px}.actions button{font-size:11px;padding:6px}.point-list{flex:1;min-height:80px;overflow:auto;padding:8px}.point-list button{display:block;width:100%;text-align:left;border:0;font-size:12px;margin:2px 0;padding:9px;overflow-wrap:anywhere}.point-list button.active{background:#e8f4f2;box-shadow:inset 3px 0 #238579}.point-list small{display:block;color:#6f8190;margin-top:4px}#fatal{display:none;padding:20px;background:#ffeded;color:#a8222c}#done{display:none;margin:0 16px 10px;padding:12px;background:#e1f2e9;color:#226745;border-radius:7px}@media(max-width:850px){header{flex-wrap:wrap}.workspace{grid-template-columns:minmax(250px,1fr) 300px}.toolbar{flex-wrap:wrap}.progress{min-width:160px}}@media(max-width:650px){.workspace{display:flex;flex-direction:column;height:auto}.viewer{height:60vh}aside{min-height:600px}.toolbar select{order:3;flex-basis:100%}}
</style></head><body>
<header><div><h1>Zweiter Durchgang: fehlende Punkte</h1><div class="muted" id="model">Sammlung wird geladen …</div></div><div class="badge" id="user"></div><div class="progress"><div id="progressText"></div><progress id="progress" max="1" value="0"></progress></div></header>
<div id="fatal" role="alert"></div><div id="done" role="status"></div>
<nav class="toolbar"><button id="prevFrame">← Frame</button><select id="frameSelect" aria-label="Frame auswählen"></select><button id="nextFrame">Frame →</button><button id="nextOpen">Nächster offener Punkt</button></nav>
<main class="workspace"><section class="viewer"><div class="wrap" id="wrap"><canvas id="canvas" aria-label="Unbeschriftetes Originalbild"></canvas></div><div class="viewtools"><button id="fit">Bild einpassen</button><span>Originalbild · Mausrad: Zoom · Ziehen: Verschieben</span></div><div class="caption" id="caption"></div></section>
<aside><section class="panel"><div class="muted">Bitte diesen Körperpunkt beurteilen:</div><h2 id="bodypart">…</h2><p class="question">Ist die vorgesehene Landmarke im Originalbild <b>sichtbar und eindeutig lokalisierbar</b>?</p><div class="ratings"><button data-rating="visible_missed">Sichtbar, aber übersehen <span class="key">1</span></button><button data-rating="not_visible">Nicht sichtbar / verdeckt <span class="key">2</span></button><button data-rating="unclear">Unklar / nicht beurteilbar <span class="key">3</span></button></div><div id="status" class="status" role="status" aria-live="polite">Jede Bewertung wird sofort gespeichert.</div><details><summary>Kommentar / Bewertung ändern</summary><textarea id="comment" maxlength="2000" aria-label="Kommentar" placeholder="Optionaler Kommentar"></textarea><div class="actions"><button id="saveComment">Kommentar speichern</button><button id="clear">Bewertung zurücksetzen</button></div></details></section>
<section class="panel point-list" id="pointList" aria-label="Fehlende Punkte in diesem Frame"></section>
<section class="panel"><details><summary>Regeln & Tasten</summary><p><b>Sichtbar:</b> Du könntest die genaue Landmarke im Bild manuell markieren. Bei der gewählten Schwelle fehlt eine angezeigte Vorhersage.</p><p><b>Nicht sichtbar:</b> Die Landmarke ist verdeckt oder außerhalb des Bildes.</p><p><b>Unklar:</b> Sichtbarkeit oder Position lässt sich z. B. wegen Unschärfe nicht sicher beurteilen. Nicht raten.</p><p>1 / 2 / 3: Bewerten · ← / →: Punkt · N / P: Frame. Nach jeder Bewertung folgt der nächste offene Punkt.</p><p>Das Originalbild zeigt keine Modellpunkte. Die Bewertungen anderer Personen werden nicht angezeigt.</p></details></section></aside></main>
<script>
'use strict';
const $=id=>document.getElementById(id),canvas=$('canvas'),ctx=canvas.getContext('2d');
const titles={visible_missed:'Sichtbar, aber übersehen',not_visible:'Nicht sichtbar / verdeckt',unclear:'Unklar / nicht beurteilbar'};
let data=null,queue=[],ratings={},version='',token='',index=0,busy=false,ready=false,image=null,imageId='';
let scale=1,tx=0,ty=0,cw=1,ch=1,drag=null;
function item(){return queue[index]}
function current(){return item()?ratings[item().item_id]:undefined}
function notice(text,error=false){$('status').textContent=text;$('status').className='status'+(error?' error':'')}
function dirty(){return $('comment').value!==(current()?.comment||'')}
function leave(){return !busy&&(!dirty()||confirm('Der Kommentar ist noch nicht gespeichert. Trotzdem wechseln?'))}
function controls(){document.querySelectorAll('[data-rating],#clear,#saveComment').forEach(b=>b.disabled=busy||!ready||!item());$('saveComment').disabled=busy||!ready||!current();$('comment').disabled=busy||!ready||!item();document.querySelectorAll('#prevFrame,#nextFrame,#nextOpen,#frameSelect,.point-list button').forEach(b=>b.disabled=busy||!item())}
function draw(){const d=window.devicePixelRatio||1;ctx.setTransform(d,0,0,d,0,0);ctx.fillStyle='#101d2b';ctx.fillRect(0,0,cw,ch);if(!image)return;ctx.save();ctx.translate(tx,ty);ctx.scale(scale,scale);ctx.drawImage(image,0,0);ctx.restore()}
function fit(){if(!image)return;scale=Math.min(cw/image.width,ch/image.height)*.96;tx=(cw-image.width*scale)/2;ty=(ch-image.height*scale)/2;draw()}
function resize(){const r=$('wrap').getBoundingClientRect();cw=r.width;ch=r.height;const d=window.devicePixelRatio||1;canvas.width=Math.round(cw*d);canvas.height=Math.round(ch*d);fit()}
function loadImage(frame){if(imageId===frame.id&&image){draw();return}ready=false;image=null;imageId=frame.id;draw();controls();const img=new Image(),wanted=frame.id;img.onload=()=>{if(imageId!==wanted)return;image=img;ready=true;fit();controls()};img.onerror=()=>{if(imageId!==wanted)return;notice('Originalbild konnte nicht geladen werden. Bitte Seite neu laden.',true);ready=false;controls()};img.src='/image/'+encodeURIComponent(frame.id)}
function render(){
 const count=queue.filter(q=>ratings[q.item_id]).length;
 $('progressText').textContent=count+' / '+queue.length+' fehlende Punkte bewertet';$('progress').max=Math.max(queue.length,1);$('progress').value=count;
 $('done').style.display=count===queue.length?'block':'none';$('done').textContent=queue.length?'Zweiter Durchgang abgeschlossen. Alle Bewertungen sind gespeichert.':'Bei dieser Schwelle gibt es keine fehlenden Punkte.';
 if(!item()){$('bodypart').textContent='Keine fehlenden Punkte';controls();return}
 const q=item(),f=data.frames[q.frame_index],r=current();$('frameSelect').value=String(q.frame_index);$('bodypart').textContent=q.label_number+'. '+q.bodypart;
 $('caption').textContent=f.video_name+' · Kamera '+f.camera+' · Originalframe '+f.original_frame_index+' · '+f.items.length+' Punkte im zweiten Durchgang';
 $('comment').value=r?.comment||'';document.querySelectorAll('[data-rating]').forEach(b=>b.classList.toggle('chosen',r?.rating===b.dataset.rating));
 $('pointList').replaceChildren();queue.forEach((entry,i)=>{if(entry.frame_index!==q.frame_index)return;const b=document.createElement('button');b.className=i===index?'active':'';b.textContent=entry.label_number+'. '+entry.bodypart;const state=document.createElement('small');state.textContent=ratings[entry.item_id]?titles[ratings[entry.item_id].rating]:'Noch offen';b.append(state);b.onclick=()=>{if(leave()){index=i;render();notice('Bewertung auswählen oder ändern.')}};$('pointList').append(b)});
 loadImage(f);controls();
}
function nextOpen(after=false,check=true){if(check&&!leave())return;const n=queue.length;for(let step=after?1:0;step<(after?n+1:n);step++){const i=(index+step)%n;if(!ratings[queue[i].item_id]){index=i;render();return}}render();notice('Alle fehlenden Punkte sind bewertet. Bewertungen sind gespeichert.')}
function movePoint(delta){if(!leave()||!queue.length)return;index=(index+delta+queue.length)%queue.length;render();notice('Bewertung auswählen oder ändern.')}
function selectFrame(f){const ids=queue.map((q,i)=>q.frame_index===f?i:-1).filter(i=>i>=0);index=ids.find(i=>!ratings[queue[i].item_id])??ids[0]??index;render();notice('Bewertung auswählen oder ändern.')}
function moveFrame(delta){if(!leave()||!item())return;selectFrame((item().frame_index+delta+data.frames.length)%data.frames.length)}
async function save(rating,advance=true,clear=false){
 if(busy||!ready||!item())return;busy=true;controls();notice('Wird gespeichert …');
 try{const response=await fetch('/api/rating',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':token},body:JSON.stringify({item_id:item().item_id,rating,comment:$('comment').value,version,clear})});const body=await response.json();if(!response.ok)throw new Error(body.error||'Speichern fehlgeschlagen');ratings=body.ratings;version=body.version;busy=false;render();notice('Gespeichert · '+new Date().toLocaleTimeString());if(advance)nextOpen(true,false)}catch(error){notice(error.message,true)}finally{busy=false;controls()}
}
document.querySelectorAll('[data-rating]').forEach(b=>b.onclick=()=>save(b.dataset.rating));$('clear').onclick=()=>save('',false,true);$('saveComment').onclick=()=>{if(current())save(current().rating,false)};
$('prevFrame').onclick=()=>moveFrame(-1);$('nextFrame').onclick=()=>moveFrame(1);$('nextOpen').onclick=()=>nextOpen();$('frameSelect').onchange=()=>{const next=Number($('frameSelect').value);if(leave())selectFrame(next);else $('frameSelect').value=String(item().frame_index);$('frameSelect').blur()};$('fit').onclick=fit;
canvas.addEventListener('wheel',e=>{e.preventDefault();if(!image)return;const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,zoom=Math.max(.03,Math.min(40,scale*Math.exp(-e.deltaY*.0015))),ratio=zoom/scale;tx=x-(x-tx)*ratio;ty=y-(y-ty)*ratio;scale=zoom;draw()},{passive:false});
canvas.onpointerdown=e=>{if(!ready)return;canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,tx,ty}};canvas.onpointermove=e=>{if(!drag)return;tx=drag.tx+e.clientX-drag.x;ty=drag.ty+e.clientY-drag.y;draw()};canvas.onpointerup=()=>{drag=null};canvas.onpointercancel=()=>{drag=null};
document.addEventListener('keydown',e=>{if(!data||busy||e.repeat||e.ctrlKey||e.altKey||e.metaKey||['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;const actions={'1':()=>save('visible_missed'),'2':()=>save('not_visible'),'3':()=>save('unclear'),'ArrowLeft':()=>movePoint(-1),'ArrowRight':()=>movePoint(1),'n':()=>moveFrame(1),'p':()=>moveFrame(-1)};if(actions[e.key]){e.preventDefault();actions[e.key]()}});
window.addEventListener('beforeunload',e=>{if(data&&(busy||dirty())){e.preventDefault();e.returnValue=''}});
new ResizeObserver(resize).observe($('wrap'));
async function init(){try{const response=await fetch('/api/data');if(!response.ok)throw new Error('Sammlung konnte nicht geladen werden.');const body=await response.json();data=body.collection;ratings=body.ratings;version=body.version;token=body.token;$('user').textContent='Bewerter: '+body.user;$('model').textContent='Snapshot '+data.snapshot+' · Zweiter Durchgang · Schwelle '+data.cutoff+' · '+data.frames.length+' Bilder';data.frames.forEach((f,i)=>{f.items.forEach(q=>queue.push({...q,frame_index:i}));const option=document.createElement('option');option.value=String(i);option.textContent=f.video_name+' · Frame '+f.original_frame_index+' · '+f.items.length+' fehlende Punkte';$('frameSelect').append(option)});nextOpen(false,false)}catch(error){$('fatal').style.display='block';$('fatal').textContent=error.message;notice(error.message,true);controls()}}
init();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--snapshot', type=int, default=None)
    parser.add_argument('--min-likelihood', type=float, default=None,
                        help='Dieselbe Schwelle wie im ersten Durchgang (Standard: 0.5).')
    parser.add_argument('--user', required=True)
    parser.add_argument('--port', type=int, default=0, help='0 wählt einen freien lokalen Port.')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args(argv)
    user = check_user(args.user)
    metadata = json.loads(
        (args.dataset / "dataset.json").read_text()
    )

    snapshot = metadata["model"]["snapshot"]
    cutoff = float(metadata["pcutoff"])

    if args.snapshot is not None and args.snapshot != snapshot:
        raise ValueError("Snapshot differs from dataset.")

    if args.min_likelihood is not None and args.min_likelihood != cutoff:
        raise ValueError("Threshold differs from phase 1.")

    collection = Collection(args.dataset, snapshot, cutoff)
    print(f'Snapshot {collection.snapshot} · zweiter Durchgang · Schwelle {collection.cutoff_text}')
    print(f'{len(collection.items)} ausgeblendete Punkte in {len(collection.frames)} Bildern; '
          f'{collection.accepted_count} Punkte gehören zum ersten Durchgang.')
    if not collection.items:
        print('Keine fehlenden Punkte bei dieser Schwelle. Kein zweiter Durchgang erforderlich.')
        return 0
    collection.output.mkdir(parents=True, exist_ok=True)
    lock = UserLock(collection.output / f'{user}.lock')
    server = None
    try:
        store = RatingStore(collection, user)
        server = make_server(collection, store, args.port)
        url = f'http://127.0.0.1:{server.server_port}'
        print(f'Benutzer: {user}\nBereits bewertet: {len(store.rows)}/{len(collection.items)}\n'
              f'Bewertungen: {store.path}\nIM BROWSER ÖFFNEN: {url}', flush=True)
        print('Browser auf dem Remote-Desktop verwenden. Beenden: Strg+C. '
              'Jede Bewertung wird sofort gespeichert.', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever(poll_interval=0.3)
    finally:
        if server is not None:
            server.server_close()
        lock.close()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\nBeendet. Bereits bestätigte Bewertungen bleiben gespeichert.')
    except Exception as exc:
        print(f'FEHLER: {exc}', file=sys.stderr)
        raise SystemExit(1)

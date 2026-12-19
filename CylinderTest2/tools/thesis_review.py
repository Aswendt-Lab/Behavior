"""Prepare and serve a private blinded two-rater review. No external dependencies."""

import argparse
import csv
import hashlib
import json
import math
import random
import secrets
import shutil
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from thesis_validation import read, write, require, sha

CHOICES = {
    "shown": ["correct", "near", "wrong", "missing"],
    "hidden": ["visible_missed", "not_visible", "unclear"],
    "extra": ["visible", "not_visible", "unclear"],
}


def prepare(source, raw, output):
    original = json.loads((source / "dataset.json").read_text())
    frames = original["frames"]
    with raw.open() as stream:
        reader = csv.reader(stream)
        _, labels, coords = (next(reader) for _ in range(3))
        keys = list(zip(labels[1:], coords[1:]))
        values = list(reader)
        table = {Path(r[0]).stem: dict(zip(keys, map(float, r[1:]))) for r in values}
    require(len(values) == len(table) == len(frames) == 240, "Wrong image count")
    require(len(set(keys)) == len(keys) == 51, "Expected 17 triples")
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    dataset = dict(
        dataset_id=sha(raw), pcutoff=0.5, labels=original["labels"], frames=[]
    )
    rows = []
    for frame in frames:
        fid = frame["id"]
        image = source / frame["image"]
        require(
            image.parent.resolve() == (source / "images").resolve()
            and image.stem == fid
            and image.name == fid + ".png"
            and sha(image) == frame["image_sha256"],
            "Frame mismatch",
        )
        shutil.copyfile(image, output / "images" / image.name)
        dataset["frames"].append(
            {k: frame[k] for k in ("id", "image", "image_sha256", "width", "height")}
        )
        for label in dataset["labels"]:
            x, y, p = [table[fid][label, k] for k in ("x", "y", "likelihood")]
            inside = 0 <= x < frame["width"] and 0 <= y < frame["height"]
            shown = inside and math.isfinite(p) and p >= 0.5
            rows.append(
                dict(
                    frame_id=fid,
                    bodypart=label,
                    x=x,
                    y=y,
                    likelihood=p,
                    inside_image=inside,
                    phase="shown" if shown else "hidden",
                )
            )
    require(len(rows) == 4080, "Wrong item count")
    write(output / "predictions.csv", rows)
    (output / "dataset.json").write_text(json.dumps(dataset, indent=2))
    for group in ("all", "forepaw", "forepaw_left", "forepaw_right"):
        group_rows = [
            r for r in rows if group == "all" or r["bodypart"].startswith(group)
        ]
        print(
            group, sum(r["phase"] == "shown" for r in group_rows), "/", len(group_rows)
        )


def queue(root, rater, phase):
    dataset = json.loads((root / "dataset.json").read_text())["dataset_id"]
    pred = read(root / "predictions.csv")
    keys = {(r["frame_id"], r["bodypart"]) for r in pred}
    require(len(keys) == len(pred) == 4080, "Invalid manifest")

    def key(r):
        return r["frame_id"], r["bodypart"]

    def ratings(who, which):
        path = (
            root / "ratings" / f"bewerter{who}.csv"
            if which == "shown"
            else (
                root / "ratings_missing/pcutoff_0.5" / f"bewerter{who}.csv"
                if which == "hidden"
                else root / f"visibility_Rater_{who}.csv"
            )
        )
        rows = read(path) if path.exists() else []
        require(
            len(set(map(key, rows))) == len(rows)
            and all(
                r["dataset_id"] == dataset
                and r["user"] == str(who)
                and r["rating"] in CHOICES[which]
                for r in rows
            ),
            "Duplicate or invalid ratings",
        )
        return path, rows

    if phase == "extra":
        wanted = set()
        for who in (1, 2):
            for part in ("shown", "hidden"):
                _, done = ratings(who, part)
                require(
                    set(map(key, done)) == {key(r) for r in pred if r["phase"] == part},
                    "Finish both passes for both raters first",
                )
                wanted.update(key(r) for r in done if r["rating"] == "wrong")
    else:
        wanted = {key(r) for r in pred if r["phase"] == phase}
    path, done = ratings(rater, phase)
    require(set(map(key, done)) <= wanted, "Unexpected review items")
    todo = [r for r in pred if key(r) in wanted]
    random.Random(6200 + rater).shuffle(todo)
    completed = set(map(key, done))
    todo = [r for r in todo if key(r) not in completed]
    return dataset, path, done, todo


PAGE = """<!doctype html><meta charset=utf-8><title>Landmark review</title>
<style>body{background:#102539;color:white;font:18px system-ui;text-align:center}
canvas{max-width:96vw;max-height:73vh}button{padding:12px 19px;margin:6px;font-size:17px}
</style><h2 id="label"></h2><canvas id="view"></canvas><div id="actions"></div>
<script>
const label=document.getElementById('label'),view=document.getElementById('view'),actions=document.getElementById('actions');
let item, busy=false;
async function next(){
 actions.replaceChildren(); view.width=0;
 item=await (await fetch('item')).json();
 if(!item.id){label.textContent='Review complete';return}
 label.textContent=item.title;
 const im=new Image();
 im.onload=()=>{view.width=im.width;view.height=im.height;
 const g=view.getContext('2d');g.drawImage(im,0,0);
 if(item.point){g.beginPath();g.arc(...item.point,9,0,2*Math.PI);
 g.strokeStyle='black';g.lineWidth=6;g.stroke();g.strokeStyle='#ffed45';g.lineWidth=3;g.stroke()}
 item.options.forEach((v,i)=>{const b=document.createElement('button');
 b.textContent=(i+1)+' '+v.replaceAll('_',' ');b.onclick=async()=>{
 if(busy)return;busy=true;const res=await fetch('save',{method:'POST',body:JSON.stringify([item.id,v])});
 if(res.ok)await next();else alert('Save failed. Reload to resume.');busy=false};actions.append(b)})};
 im.src='image?id='+item.id}
document.onkeydown=e=>{if(!e.repeat)actions.children[Number(e.key)-1]?.click()};next()
</script>"""


def serve(root, rater, phase, port):
    dataset, path, done, todo = queue(root, rater, phase)
    folder = "/" + secrets.token_urlsafe(24) + "/"
    print("Remaining", len(todo), "of", len(done) + len(todo), flush=True)
    if not todo:
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    def item_id():
        return hashlib.sha256(
            str((dataset, rater, phase, len(done))).encode()
        ).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, data, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == folder:
                return self.respond(PAGE.encode(), "text/html")
            if self.path == folder + "item":
                obj = {}
                if todo:
                    r = todo[0]
                    task = {
                        "shown": "Location",
                        "hidden": "Visibility",
                        "extra": "Visibility review",
                    }[phase]
                    obj = dict(
                        id=item_id(),
                        title=f"{task}   {len(done) + 1}/{len(done) + len(todo)}   {r['bodypart']}",
                        options=CHOICES[phase],
                    )
                    if phase == "shown":
                        obj["point"] = [float(r["x"]), float(r["y"])]
                return self.respond(json.dumps(obj).encode(), "application/json")
            if todo and self.path == folder + "image?id=" + item_id():
                return self.respond(
                    (root / "images" / (todo[0]["frame_id"] + ".png")).read_bytes(),
                    "image/png",
                )
            self.send_error(404)

        def do_POST(self):
            if (
                not todo
                or self.path != folder + "save"
                or self.headers.get("Origin") != f"http://127.0.0.1:{port}"
            ):
                return self.send_error(403)
            answer = json.loads(
                self.rfile.read(min(256, int(self.headers["Content-Length"])))
            )
            if answer not in [[item_id(), v] for v in CHOICES[phase]]:
                return self.send_error(409)
            if (read(path) if path.exists() else []) != done:
                return self.send_error(409)
            row = dict(
                dataset_id=dataset,
                user=str(rater),
                frame_id=todo[0]["frame_id"],
                bodypart=todo[0]["bodypart"],
                rating=answer[1],
            )
            if phase == "extra":
                row["visibility"] = answer[1]
            tmp = path.with_suffix(".tmp")
            write(tmp, done + [row])
            tmp.replace(path)
            done.append(row)
            todo.pop(0)
            self.respond(b"ok", "text/plain")

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{port}{folder}", flush=True)
        server.serve_forever()


def audit(root):
    for phase in CHOICES:
        for who in (1, 2):
            try:
                _, _, done, todo = queue(root, who, phase)
            except ValueError as exc:
                if phase == "extra" and str(exc).startswith("Finish both"):
                    print("Supplementary review pending both passes")
                    return
                raise
            print(
                who,
                phase,
                "rated",
                len(done),
                "unrated",
                len(todo),
                "missing",
                sum(r["rating"] == "missing" for r in done),
                "unclear",
                sum(r["rating"] == "unclear" for r in done),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    for key in ("source", "raw", "output"):
        setup.add_argument(key, type=Path)
    review = commands.add_parser("serve")
    review.add_argument("root", type=Path)
    review.add_argument("rater", type=int, choices=[1, 2])
    review.add_argument("phase", choices=CHOICES)
    review.add_argument("--port", type=int, default=8791)
    commands.add_parser("audit").add_argument("root", type=Path)
    args = vars(parser.parse_args())
    {"prepare": prepare, "serve": serve, "audit": audit}[args.pop("command")](**args)

#!/usr/bin/env python3
"""Local-only, CPU-only cylinder annotation review server."""
import argparse, csv, hashlib, io, json, math, mimetypes, os, sqlite3, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

BASE=Path(__file__).resolve().parent
PAWS=['forepaw_left','forepaw_right']
EXTRA=[f'{part}_{side}' for part in ('wrist','elbow','shoulder') for side in ('left','right')]+[f'digit{n}_{side}' for side in ('left','right') for n in range(2,6)]
STATES={'legacy','unreviewed','visible','occluded','uncertain','not_visible'}
def key(s):
    s=str(s).replace('\\','/')
    i=s.find('labeled-data/')
    if i<0: raise ValueError(f'No labeled-data path: {s}')
    p=s[i:]
    if '..' in Path(p).parts: raise ValueError('Unsafe image path')
    return p
def num(s):
    try:
        v=float(s)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError): return None
def load_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f: rows=list(csv.reader(f))
    if len(rows)<4 or rows[1][0]!='bodyparts' or rows[2][0]!='coords': raise ValueError(f'Expected DLC/LP three header rows: {path}')
    cols=[(i,b,c) for i,(b,c) in enumerate(zip(rows[1],rows[2])) if b and c in ('x','y','likelihood')]
    names=list(dict.fromkeys(b for _,b,_ in cols))
    if not names: raise ValueError(f'No pose columns: {path}')
    idx=min(i for i,_,_ in cols)
    setidx=next((i for i,c in enumerate(rows[0]) if c=='set'),None)
    out={}
    for row in rows[3:]:
        if not row or not row[0]: continue
        p=key('/'.join(row[:idx]))
        if p in out: raise ValueError(f'Duplicate image: {p}')
        vals={b:{} for b in names}
        for i,b,c in cols: vals[b][c]=num(row[i]) if i<len(row) else None
        out[p]={'points':vals,'split':row[setidx] if setidx is not None and setidx<len(row) else 'unknown'}
    return names,out
def finite_xy(p):
    return all(isinstance(p.get(c),(int,float)) and math.isfinite(p[c]) for c in ('x','y'))

class Project:
    def __init__(self,a):
        self.root=Path(a.root).resolve()
        self.annotations=Path(a.annotations).resolve()
        self.output=Path(a.output).resolve()
        if self.output==self.root or self.root in self.output.parents:
            raise ValueError('Choose an output directory outside the original DLC project.')
        self.output.mkdir(parents=True,exist_ok=True)
        self.original_names,self.gt=load_csv(self.annotations)
        self.names=list(dict.fromkeys(self.original_names+EXTRA))
        self.models={}
        for spec in a.prediction:
            name,path=spec.split('=',1)
            if name in self.models: raise ValueError('Duplicate model name')
            _,self.models[name]=load_csv(path)
        partition={}
        if a.split:
            _,split=load_csv(a.split)
            partition={p:v['split'] for p,v in split.items()}
        historical=set()
        if a.historical_holdout:
            # One full image path per line, generated from trusted original metadata.
            historical={key(s.strip()) for s in Path(a.historical_holdout).read_text().splitlines() if s.strip()}
        self.frames=[]
        for p,v in self.gt.items():
            img=(self.root/p).resolve()
            if not img.is_file() or self.root not in img.parents: continue
            split='historical_holdout' if p in historical else partition.get(p,'unknown')
            if split not in ('train','validation','test','historical_holdout'): split='unknown'
            errors=[]; gaps=[]
            for b in PAWS:
                g=v['points'].get(b,{})
                candidates=[m[p]['points'].get(b,{}) for m in self.models.values() if p in m]
                candidates=[q for q in candidates if finite_xy(q) and (q.get('likelihood') or 0)>=.5]
                if finite_xy(g):
                    errors.extend(math.hypot(q['x']-g['x'],q['y']-g['y']) for q in candidates)
                for i,q in enumerate(candidates):
                    gaps.extend(math.hypot(q['x']-t['x'],q['y']-t['y']) for t in candidates[i+1:])
            self.frames.append({'path':p,'split':split,'score':round(max(errors+gaps+[0]),2)})
        self.paths={f['path']:f for f in self.frames}
        if not self.frames: raise ValueError('No annotation images exist under root')
        self.db=self.output/'annotations.sqlite3'
        fingerprint=hashlib.sha256(self.annotations.read_bytes()+json.dumps([(f['path'],f['split']) for f in self.frames]).encode()+json.dumps(self.names).encode()).hexdigest()
        with self.connect() as c:
            c.execute('create table if not exists meta (k text primary key,v text)')
            old=c.execute("select v from meta where k='source'").fetchone()
            if old and old[0]!=fingerprint: raise ValueError('Output belongs to a different source or partition; choose a fresh output.')
            c.execute("insert or ignore into meta values ('source',?)",(fingerprint,))
            c.execute('create table if not exists edits (path text primary key, revision integer not null, data text not null)')
        print(f'{len(self.frames)} readable images / {len(self.gt)} annotations; {len(self.names)} landmarks; models {list(self.models)}',flush=True)
    def connect(self): return sqlite3.connect(self.db,timeout=20)
    def initial(self,p):
        pts={}
        for b in self.names:
            g=self.gt[p]['points'].get(b,{})
            pts[b]={'x':g.get('x'),'y':g.get('y'),'state':'legacy' if finite_xy(g) else 'unreviewed'}
        return {'points':pts,'reviewed':False,'note':''}
    def read(self,p,c=None):
        if p not in self.paths: raise ValueError('Unknown image')
        if c is None:
            with self.connect() as db: return self.read(p,db)
        row=c.execute('select revision,data from edits where path=?',(p,)).fetchone()
        return (row[0],json.loads(row[1])) if row else (0,self.initial(p))
    def save(self,p,revision,data):
        if p not in self.paths or set(data['points'])!=set(self.names): raise ValueError('Invalid image or landmark schema')
        clean={}
        for b,q in data['points'].items():
            state=q['state']; x=num(q.get('x')); y=num(q.get('y'))
            if state not in STATES: raise ValueError('Unknown status')
            if state in ('visible','legacy') and (x is None or y is None): raise ValueError('Visible point requires coordinates')
            if state=='legacy' and q!=self.initial(p)['points'][b]: raise ValueError('Legacy points cannot be edited without review')
            if state in ('occluded','not_visible','unreviewed'): x=y=None
            if (x is None)!=(y is None) or (x is not None and (x<0 or y<0)): raise ValueError('Invalid coordinates')
            clean[b]={'x':x,'y':y,'state':state}
        value={'points':clean,'reviewed':bool(data.get('reviewed')),'note':str(data.get('note',''))[:4000]}
        with self.connect() as c:
            c.execute('begin immediate')
            rev,_=self.read(p,c)
            if rev!=revision: raise RuntimeError('Another browser changed this image. Reload before editing.')
            c.execute('insert into edits values (?,?,?) on conflict(path) do update set revision=excluded.revision,data=excluded.data',(p,rev+1,json.dumps(value)))
        return rev+1
    def export(self):
        target=self.output/'exports'/time.strftime('%Y%m%d_%H%M%S')
        target.mkdir(parents=True,exist_ok=False)
        # Snapshot one transaction. Explicit split exports never include unknown/holdout.
        with self.connect() as c:
            c.execute('begin')
            records=[(f,*self.read(f['path'],c)) for f in self.frames]
        def write_pose(path, subset):
            with path.open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['scorer']+['maswendt_review']*(2*len(self.names)))
                w.writerow(['bodyparts']+[b for b in self.names for _ in range(2)])
                w.writerow(['coords']+['x','y']*len(self.names))
                for frame,rev,d in subset:
                    row=[frame['path']]
                    for b in self.names:
                        q=d['points'][b]
                        row.extend([q['x'],q['y']] if q['state'] in ('legacy','visible') else ['', ''])
                    w.writerow(row)
        write_pose(target/'CollectedData_review_all.csv',records)
        for split in ('train','validation','test','historical_holdout','unknown'):
            write_pose(target/f'CollectedData_{split}.csv',[x for x in records if x[0]['split']==split])
        with (target/'annotation_status.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['image','split','revision','frame_reviewed','landmark','state','x','y','note'])
            for fr,rev,d in records:
                for b,q in d['points'].items(): w.writerow([fr['path'],fr['split'],rev,d['reviewed'],b,q['state'],q['x'],q['y'],d['note']])
        (target/'provenance.json').write_text(json.dumps({'source':str(self.annotations),'source_sha256':hashlib.sha256(self.annotations.read_bytes()).hexdigest(),'image_root':str(self.root),'landmarks':self.names,'frames':len(records),'edited_frames':sum(r>0 for _,r,_ in records),'note':'Review only; partition manifests require approval before training. Legacy annotations copied; unreviewed/occluded/uncertain/not_visible excluded from coordinate output.'},indent=2))
        try:
            import pandas as pd
            for file in target.glob('CollectedData_*.csv'):
                df=pd.read_csv(file,header=[0,1,2],index_col=0)
                if len(df):
                    df.index=pd.MultiIndex.from_tuples([tuple(x.split('/')) for x in df.index])
                df.to_hdf(file.with_suffix('.h5'),key='df_with_missing',mode='w')
        except ImportError: pass
        except Exception as e: (target/'HDF5_WARNING.txt').write_text(str(e))
        return str(target)

def serve(a):
    pr=Project(a)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def send(self,data,typ='application/json',code=200):
            if typ=='application/json': data=json.dumps(data,allow_nan=False).encode()
            self.send_response(code); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(data)
        def check_host(self):
            if self.headers.get('Host','').split(':')[0] not in ('127.0.0.1','localhost'): raise ValueError('Only loopback host allowed')
        def do_GET(self):
            try:
                self.check_host()
                u=urlparse(self.path); q=parse_qs(u.query); p=q.get('path',[''])[0]
                if u.path=='/': return self.send((BASE/'index.html').read_bytes(),'text/html; charset=utf-8')
                if u.path=='/api/list':
                    with pr.connect() as c: edits={p:(rev,json.loads(d)['reviewed']) for p,rev,d in c.execute('select path,revision,data from edits')}
                    return self.send({'frames':[dict(f,revision=edits.get(f['path'],(0,False))[0],reviewed=edits.get(f['path'],(0,False))[1]) for f in pr.frames],'names':pr.names,'original':pr.original_names,'models':list(pr.models)})
                if u.path=='/api/frame':
                    rev,d=pr.read(p)
                    return self.send({'revision':rev,'data':d,'original':pr.initial(p),'models':{n:m[p]['points'] for n,m in pr.models.items() if p in m}})
                if u.path=='/image':
                    if p not in pr.paths: raise ValueError('Unknown image')
                    img=(pr.root/p).resolve()
                    if pr.root not in img.parents: raise ValueError('Invalid image')
                    return self.send(img.read_bytes(),mimetypes.guess_type(img)[0] or 'application/octet-stream')
                return self.send({'error':'Not found'},code=404)
            except Exception as e: self.send({'error':str(e)},code=400)
        def do_POST(self):
            try:
                self.check_host()
                # Reject cross-origin browser requests; local only.
                origin=self.headers.get('Origin')
                if origin and urlparse(origin).netloc!=self.headers.get('Host'): raise ValueError('Cross-origin request rejected')
                if self.headers.get('Content-Type','').split(';')[0]!='application/json': raise ValueError('JSON required')
                length=int(self.headers.get('Content-Length','0'))
                if length>1000000: raise ValueError('Request too large')
                d=json.loads(self.rfile.read(length))
                if self.path=='/api/save': return self.send({'revision':pr.save(d['path'],d['revision'],d['data'])})
                if self.path=='/api/export': return self.send({'path':pr.export()})
                return self.send({'error':'Not found'},code=404)
            except RuntimeError as e: self.send({'error':str(e)},code=409)
            except Exception as e: self.send({'error':str(e)},code=400)
    print(f'Open http://127.0.0.1:{a.port} (local only). Progress: {pr.db}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root',required=True); a.add_argument('--annotations',required=True); a.add_argument('--output',required=True)
    a.add_argument('--prediction',action='append',default=[],metavar='NAME=CSV')
    a.add_argument('--split',help='LP predictions.csv with actual partition names')
    a.add_argument('--historical-holdout',help='Optional text file of historical held-out image paths')
    a.add_argument('--port',type=int,default=8765)
    serve(a.parse_args())

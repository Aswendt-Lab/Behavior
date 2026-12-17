"""Standard-library API smoke test (synthetic images; no research data)."""
import csv,json,subprocess,sys,tempfile,time,urllib.request,urllib.error,base64,socket
from pathlib import Path
BASE=Path(__file__).resolve().parent
def run():
    with tempfile.TemporaryDirectory() as td:
        r=Path(td); root=r/'source'; root.mkdir()
        paths=['labeled-data/rec1/img001.png','labeled-data/rec2/img002.png']
        for p in paths:
            f=root/p; f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0uUAAAAASUVORK5CYII='))
        gt=r/'gt.csv'; pred=r/'pred.csv'
        with gt.open('w') as f: csv.writer(f).writerows([['scorer','s','s','s','s'],['bodyparts','forepaw_left','forepaw_left','forepaw_right','forepaw_right'],['coords','x','y','x','y'],[paths[0],0,0,0,0],[paths[1],0,0,'','']])
        with pred.open('w') as f: csv.writer(f).writerows([['scorer','s','s','s','s','s','s','set'],['bodyparts','forepaw_left','forepaw_left','forepaw_left','forepaw_right','forepaw_right','forepaw_right',''],['coords','x','y','likelihood','x','y','likelihood',''],[paths[0],0,0,.99,0,0,.01,'train'],[paths[1],0,0,.99,0,0,.01,'validation']])
        before=gt.read_bytes()
        with socket.socket() as s: s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        proc=subprocess.Popen([sys.executable,str(BASE/'annotator.py'),'--root',str(root),'--annotations',str(gt),'--output',str(r/'review'),'--prediction','M2a='+str(pred),'--split',str(pred),'--port',str(port)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        def request(path,body=None):
            data=json.dumps(body).encode() if body is not None else None
            req=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=data,headers={'Content-Type':'application/json'} if data else {})
            with urllib.request.urlopen(req) as f:return f.read()
        def api(path,body=None):return json.loads(request(path,body))
        try:
            for i in range(100):
                try: catalog=api('/api/list');break
                except OSError: time.sleep(.1)
            else: raise RuntimeError('Server did not start')
            assert len(catalog['frames'])==2 and len(catalog['names'])==16
            assert b'Cylinder Annotation Studio' in request('/')
            path='/api/frame?path='+paths[0]
            d=api(path);assert d['revision']==0
            assert d['data']['points']['forepaw_left']['state']=='legacy'
            assert d['models']['M2a']['forepaw_right']['likelihood']==.01
            d['data']['points']['wrist_left']={'x':0,'y':0,'state':'visible'}
            d['data']['points']['wrist_right']={'x':None,'y':None,'state':'occluded'}
            d['data']['note']='review'; d['data']['reviewed']=True
            body={'path':paths[0],'revision':0,'data':d['data']}
            assert api('/api/save',body)['revision']==1
            assert api(path)['data']==d['data']
            try: api('/api/save',body);raise AssertionError('stale revision accepted')
            except urllib.error.HTTPError as e: assert e.code==409
            out=Path(api('/api/export',{})['path'])
            assert len(list(csv.reader((out/'CollectedData_train.csv').open())))==4
            assert len(list(csv.reader((out/'CollectedData_validation.csv').open())))==4
            states=list(csv.DictReader((out/'annotation_status.csv').open()))
            assert any(row['landmark']=='wrist_right' and row['state']=='occluded' for row in states)
            assert any(row['landmark']=='wrist_left' and row['state']=='visible' for row in states)
            assert gt.read_bytes()==before
            try: request('/image?path=../../etc/passwd');raise AssertionError('unsafe path accepted')
            except urllib.error.HTTPError as e: assert e.code==400
            print('PASS: load, images, model overlay data, edit persistence, revision conflict, partition export, original preservation, path restriction')
        finally:
            proc.terminate();proc.wait(timeout=10)
            print(proc.stdout.read().decode())
if __name__=='__main__':run()

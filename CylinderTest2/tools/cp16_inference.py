#!/usr/bin/env python3
"""Preflight and sequential inference of the seven archived RF training pairs.
1041 deliberately excluded until its labels and video provenance are resolved.
Run in mightymouse inside tmux. No classifier training or source edits.
"""
import argparse, json, re, subprocess, shutil, datetime
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--dlc-root',type=Path,required=True)
    ap.add_argument('--run',type=Path,help='Resume the SAME run after reviewing logs')
    ap.add_argument('--preflight-only',action='store_true')
    a=ap.parse_args(); r=a.root.resolve(); m=r/'experiments/CP09_MouseIdentity/models/M2a_MouseViT_768'
    t=a.dlc_root/'touch_classifier_snapshot_6200_retrained_1030_1036_plus1041_v4'
    o=a.run or r/'experiments/CP16_BehavioralDetection/inference'/datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S')
    assert m.is_dir(),m
    for part in ['inputs','predictions','logs']: (o/part).mkdir(parents=True,exist_ok=True)
    q=json.loads((t/'training_request.json').read_text()); labels=pd.read_csv(t/'reviewed_frame_labels.csv')
    assert len(q['training'])==7
    source_names=labels.source_video.map(lambda x:Path(str(x)).name)
    rows=[]
    for entry in q['training']:
        rec=Path(entry['run']).name
        assert len(entry['videos'])==2
        for cam,v in enumerate(entry['videos'],1):
            p=Path(v['path']); assert p.is_file() and p.stat().st_size==v['bytes'],p
            assert p.parent.name==f'camera-{cam}',p
            cap=cv2.VideoCapture(str(p)); assert cap.isOpened(),p
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
            w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
            assert n>0 and fps>0
            g=labels[source_names==p.name]; assert len(g)>0,p
            f=pd.to_numeric(g[f'frame{cam}'],errors='raise').dropna().to_numpy()
            assert len(f)>0 and np.all((f>=0)&(f<n)&(f==np.floor(f))),p
            rows.append(dict(recording=rec,camera=cam,source=str(p),source_bytes=p.stat().st_size,frames=n,fps=fps,width=w,height=h,reviewed_rows=len(g),indexed_labels=len(f)))
            print(rec,'CAM',cam,'FRAMES',n,'FPS',fps,'LABELS',len(g),flush=True)
    manifest=pd.DataFrame(rows); assert len(manifest)==14
    path=o/'inference_manifest.csv'
    if path.exists(): assert pd.read_csv(path).equals(manifest), 'Manifest changed; create new run'
    else: manifest.to_csv(path,index=False)
    print('RUN:',o,'TOTAL FRAMES:',manifest.frames.sum(),'1041 EXCLUDED',flush=True)
    if a.preflight_only:return
    done=[]
    for k,row in manifest.iterrows():
        name=re.sub(r'[^A-Za-z0-9_-]','_',f'CP16_{o.name}_{row.recording}_camera{row.camera}')
        v=o/'inputs'/(name+'.mp4'); source=Path(row.source)
        if not v.exists():
            tmp=v.with_suffix('.partial.mp4'); subprocess.run(['cp','--reflink=auto','--preserve=timestamps',str(source),str(tmp)],check=True); tmp.replace(v)
        assert v.stat().st_size==source.stat().st_size
        pred=m/'video_preds'/(name+'.csv'); log=o/'logs'/(name+'.log')
        dest=o/'predictions'/f'{row.recording}_camera{row.camera}.csv'
        print(f'START {k+1}/14: {row.recording} camera {row.camera}',flush=True)
        def verify(p):
            x=pd.read_csv(p,header=[0,1,2],index_col=0)
            assert len(x)==int(row.frames),(p,len(x),row.frames)
            assert np.array_equal(pd.to_numeric(x.index),np.arange(len(x))),p
            assert len(set(x.columns.get_level_values(1)))==17,p
            for paw in ['forepaw_left','forepaw_right']:
                for coord in ['x','y','likelihood']: assert x.xs((paw,coord),axis=1,level=[1,2]).shape[1]==1,p
            return len(x)
        if not pred.exists():
            with log.open('a') as f: subprocess.run(['litpose','predict',str(m),str(v),'--reader','opencv','--batch_size','4','--overrides','eval.confidence_thresh_for_vid=0.5'],stdout=f,stderr=subprocess.STDOUT,check=True)
        n=verify(pred)
        if not dest.exists(): shutil.copy2(pred,dest)
        assert dest.read_bytes()==pred.read_bytes(),dest
        done.append(dict(recording=row.recording,camera=row.camera,frames=n,source=str(source),prediction=str(dest),status='PASS'))
        tmp=o/'inference_progress.partial.csv';pd.DataFrame(done).to_csv(tmp,index=False);tmp.replace(o/'inference_progress.csv')
        print(f'COMPLETED {k+1}/14: {dest}',flush=True)
    print('CP16B completed 14 videos; 1041 and behavioral validation pending.',flush=True)
if __name__=='__main__': main()

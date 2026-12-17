#!/usr/bin/env python3
"""Read-only inventory by default; --apply stages verified copies, never deletes sources."""
import argparse, csv, hashlib, json, os, shutil, subprocess
from pathlib import Path
DEFAULT=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def probe(p):
    j=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height,r_frame_rate,duration','-of','json',str(p)]))
    return j['streams'][0]
def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('--root',type=Path,default=DEFAULT); a.add_argument('--dlc-root',type=Path,help='Original DLC project, required for --stage-private'); a.add_argument('--apply',action='store_true'); a.add_argument('--stage-private',action='store_true',help='Copy essential external RF and rating artifacts into ignored local_only, not raw videos'); z=a.parse_args()
    r=z.root.resolve()
    if not (r/'experiments').is_dir(): raise SystemExit(f'Not a CylinderTest2 experiment root: {r}')
    if z.stage_private:
        if not z.dlc_root or not z.dlc_root.is_dir():
            a.error('--stage-private requires a valid --dlc-root')
        dlc=z.dlc_root.resolve()
        rf=dlc/'touch_classifier_snapshot_6200_retrained_1030_1036_plus1041_v4'
    p15=r/'experiments/CP15_FinalModelSelection'; out=r/'docs'
    items=[]
    def record(src,dest,kind,required=False):
        status='missing'
        if src.is_file():
            status='available'
            if z.apply:
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists() and sha(dest)!=sha(src): raise RuntimeError(f'Refusing to overwrite differing {dest}')
                if not dest.exists(): shutil.copy2(src,dest)
                status='verified-copy' if sha(dest)==sha(src) else 'ERROR'
                assert status=='verified-copy'
        items.append(dict(kind=kind,required=required,source=str(src),destination=str(dest),status=status,bytes=src.stat().st_size if src.is_file() else None,sha256=sha(src) if src.is_file() else None))
        print(status,kind,src)
    for name in ['final_pose_metrics_pcutoff05.csv']:
        record(p15/name,out/'results'/name,'metric',True)
    record(p15/'comparison_videos/video_detection_coverage.csv',out/'results/video_detection_coverage.csv','metric',True)
    for folder,names in [
      ('A1_DLC6200_finetune/CP07c_manual_evaluation',['forepaw_metrics.csv','paired_improvement.csv','identity_swap_analysis.csv']),
      ('A2_ROI_inference',['A0_A1_A2_metrics.csv','A2_paired_improvement.csv','A0_A1_A2_identity_swaps.csv']),
      ('CP13_FinalOptimization',['M2a_vs_M4b_metrics.csv','confidence_threshold_evaluation.csv','logs/intensive_40k_status.log']),
      ('C1_LightningPose_supervised',['logs/intensive_campaign_status.log']),
      ('CP11_MouseTemporal',['logs/temporal_campaign_status.log']),
    ]:
        for name in names: record(r/'experiments'/folder/name,out/'results'/folder.split('/')[0]/Path(name).name,'metric-log')
    # Video sources have actual content; do not generate or substitute synthetic examples.
    for vid,n,frames in [('MN',900,[170,213,437]),('PB24',1800,[62,1009])]:
        src=p15/'comparison_videos'/f'{vid}_four_models_pcutoff05.mp4'
        dest=out/'examples'/f'{vid}_four_models_pcutoff05.mp4'
        record(src,dest,'video',True)
        if z.apply and dest.is_file():
            meta=probe(dest); assert int(meta['nb_read_frames'])==n,(dest,meta)
            assert meta['r_frame_rate']=='30/1',(dest,meta)
            for i in frames:
                frame=out/'examples'/f'{vid}_frame_{i:04d}.png'
                if not frame.exists(): subprocess.run(['ffmpeg','-v','error','-i',str(dest),'-vf',f'select=eq(n\\,{i})','-frames:v','1',str(frame)],check=True)
            print('Verified video',vid,meta)
    if z.stage_private:
        for name in ['reviewed_frame_labels.csv','training_request.json','training_complete.json','training_summary.csv','training_request_before_weight_fix.json','touch_classifier_snapshot_6200.joblib']:
            record(rf/name,r/'local_only/RF_V4_archive'/name,'private-RF',True)
        for name in ['excel_manual_markers_normalized.csv']:
            record(dlc/'skriptstoPython/CylinderValidationPawtouch'/name,r/'local_only/manual_validation'/name,'private-labels',True)
        for name in ['manual_events_1079_final_adjudicated.csv','manual_event_phases_1079_corrected_v3.csv']:
            record(dlc/'touch_tests_6200_roi05/0_1079_2025-08-09_13-01-59'/name,r/'local_only/manual_validation/1079'/name,'private-labels',True)
    inventory=[]
    for p in sorted((r/'experiments').rglob('*')):
        if p.is_symlink(): inventory.append({'path':str(p.relative_to(r)),'type':'symlink','bytes':0,'target':os.readlink(p)}); continue
        if not p.is_file(): continue
        kind='checkpoint' if p.suffix in {'.ckpt','.pt','.pth','.joblib'} else 'video' if p.suffix.lower() in {'.mp4','.avi','.mov','.mkv'} else 'file'
        inventory.append({'path':str(p.relative_to(r)),'type':kind,'bytes':p.stat().st_size,'target':''})
    print('Inventory:',len(inventory),'experiment items; total bytes',sum(x['bytes'] for x in inventory))
    if z.apply:
        private=r/'local_only/migration'; private.mkdir(parents=True,exist_ok=True)
        (private/'staging_manifest.json').write_text(json.dumps(items,indent=2))
        with (private/'experiment_inventory.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['path','type','bytes','target']);w.writeheader();w.writerows(inventory)
    missing=[x['source'] for x in items if x['required'] and x['status']=='missing']
    if missing: raise SystemExit('Required files missing; resolve before declaring complete: '+str(missing))
    print('APPLIED' if z.apply else 'DRY RUN ONLY; use --apply to copy')
if __name__=='__main__':main()

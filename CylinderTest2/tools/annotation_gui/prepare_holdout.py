"""Recover the historical DLC test image paths from trusted local project metadata."""
import argparse,pickle
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('dataset');p.add_argument('output')
a=p.parse_args()
r=Path(a.dataset)
d=pd.read_hdf(r/'CollectedData_maswendt.h5')
# Only load the trusted historical project pickle, never a downloaded/untrusted pickle.
with (r/'Documentation_data-CylinderBottomUp_90shuffle1.pickle').open('rb') as f:
    details,train,test,fraction=pickle.load(f)
train=list(map(int,train));test=list(map(int,test))
assert len(d)==1639 and len(train)==1475 and len(test)==164
assert not set(train)&set(test) and set(train)|set(test)==set(range(len(d)))
assert len(details)==len(train)
assert all(tuple(item['image'])==tuple(d.index[i]) for item,i in zip(details,train)), 'Historical metadata and HDF row order mismatch'
paths=['/'.join(map(str,d.index[i])) for i in test]
Path(a.output).write_text('\n'.join(paths)+'\n')
print('Historical holdout:',len(paths),'images')

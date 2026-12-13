import gzip,json,glob,os,numpy as np
for f in sorted(glob.glob(os.path.expanduser('~/rlvr-data/n6/*/ver_*.json.gz')),key=os.path.basename):
    r=json.load(gzip.open(f,'rt')); g=np.array(r['per_step']['grad_norm']); nz=np.nonzero(g)[0]+1
    if 'sft' in r['name']: continue
    print(f"{r['name']:45s} nonzero {len(nz):3d}/500 last {nz.max() if len(nz) else '-'} in last100 {np.sum(nz>400)}")

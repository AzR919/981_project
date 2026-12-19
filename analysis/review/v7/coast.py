import gzip,json,glob,os,numpy as np
fs=sorted(glob.glob(os.path.expanduser('~/rlvr-data/n6/*/ver_*grpo*.json.gz'))+glob.glob(os.path.expanduser('~/rlvr-data/rd/*/ver_*T3000*.json.gz')),key=os.path.basename)
for f in fs:
    r=json.load(gzip.open(f,'rt')); g=np.array(r['per_step']['grad_norm']); nz=np.nonzero(g)[0]+1
    tr={l['step']:l['train']['1']['mean'] for l in r['log']}; he={l['step']:l['held']['1']['mean'] for l in r['log']}
    if he[max(he)]>=1e-3: continue
    last=nz.max(); k=max(s for s in tr if s<=last)
    # is there a zero-grad stretch starting at last with Yes at that time
    print(f"{r['name']:48s} last nonzero grad step {last:4d}; train Yes at step {k}: {tr[k]:.3g}, held {he[k]:.3g}; held end {he[max(he)]:.2g}")

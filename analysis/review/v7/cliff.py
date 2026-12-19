import gzip,json,glob,os,numpy as np
for m in ('0.9','0.95'):
  for s in range(3):
    f=glob.glob(os.path.expanduser(f'~/rlvr-data/n6/*/ver_m{m}_grpo_adam1e-06_ref_T500_s{s}.json.gz'))[0]; r=json.load(gzip.open(f,'rt')); ps=r['per_step']
    tr={l['step']:l['train']['1']['mean'] for l in r['log']}
    print(m,s,'train Yes 6-10:',' '.join(f"{tr[k]:.3f}" for k in range(6,11)),'| min',f"{min(tr[k] for k in range(1,11)):.3f}",'| grad 9-16:',' '.join('0' if g==0 else f"{g:.0f}" for g in ps['grad_norm'][8:16]),'| mixMin 9-16:',[None if v is None or v!=v else round(v,2) for v in ps['mixed_minority'][8:16]])

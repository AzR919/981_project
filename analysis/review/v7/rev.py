import gzip,json,glob,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser('~/rlvr-data/rd/*/ver_m0.99*sw100*.json.gz'))+glob.glob(os.path.expanduser('~/rlvr-data/rd/*/ver_m0.99_grpo_adam1e-06_ref_T600*.json.gz')):
    r=json.load(gzip.open(f,'rt')); R[r['name']]=r
V="ver_m0.99_grpo_adam1e-06_ref"
for t in ("sw100-kl1forward","sw100-dose0.1","sw100-guided"):
  for s in range(3):
    r=R[f"{V}_{t}_T600_s{s}"]; log=r['log']
    y={l['step']:l['held']['1']['mean'] for l in log}; n={l['step']:l['held']['0']['mean'] for l in log}
    yb={l['step']:1-l['held']['1']['below_half'] for l in log}; nb={l['step']:1-l['held']['0']['below_half'] for l in log}
    ks=sorted(k for k in y if k>=150 and k%50==0)
    first=next(k for k in sorted(y) if k>100 and y[k]>=0.5) if any(y[k]>=0.5 for k in y if k>100) else None
    after=[y[k] for k in sorted(y) if first and k>=first]
    print(t,s,"Yes:",' '.join(f"{k}:{y[k]:.2f}" for k in ks)," | min after first>=.5: %s"%(f"{min(after):.2f}" if after else '-'))
    print("    No acc(>.5) end %.3f, Yes acc end %.3f, bal %.3f; Yes acc at 500 %.3f bal500 %.3f | No mean end %.4f"%(nb[600],yb[600],(nb[600]+yb[600])/2,yb[500],(nb[500]+yb[500])/2,n[600]))
    # train
    pp=r['per_prompt']; c=np.array(pp['train_cls']); p=np.exp(pp['train_logp_end'])
    print("    train Yes end p:",np.round(p[c==1],3), " train No min %.3f mean %.4f"%(p[c==0].min(),p[c==0].mean()))

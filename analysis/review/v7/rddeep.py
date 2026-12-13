import gzip,json,glob,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser('~/rlvr-data/rd/*/ver_*.json.gz')):
    r=json.load(gzip.open(f,'rt')); R[r['name']]=r
N={}
for f in glob.glob(os.path.expanduser('~/rlvr-data/n6/*/ver_m0.99_grpo_adam1e-06_ref_T500*.json.gz'))+glob.glob(os.path.expanduser('~/rlvr-data/n6/*/ver_m0.99_grpo_adam1e-06_cw1_ref_T500*.json.gz'))+glob.glob(os.path.expanduser('~/rlvr-data/n6/*/ver_m0.9_grpo_adam1e-06_ref_T500*.json.gz')):
    r=json.load(gzip.open(f,'rt')); N[r['name']]=r
V="ver_m0.99_grpo_adam1e-06_ref"
arms={"control":"","balance":"sw100-balance","cw1":"sw100-cw1","KLsw":"sw100-kl1forwardkl-refswitch","pass4":"sw100-advrlookpassk4","KLstart":"sw100-kl1forward","dose0.1":"sw100-dose0.1","guided":"sw100-guided"}
for s in range(3):
    print("=== seed",s)
    n6=N[f"{V}_T500_s{s}"]; n6s={l['step']:l['held']['1']['mean'] for l in n6['log']}
    ends={}
    for a,t in arms.items():
        nm="_".join(x for x in (V,t,"T600",f"s{s}") if x); r=R[nm]
        ps=r['per_step']; gn=np.array(ps['grad_norm']); mx=ps['mixed']
        y={l['step']:l['held']['1']['mean'] for l in r['log']}
        common=[k for k in y if k in n6s]
        pre=[k for k in common if k<=100]
        dpre=max(abs(y[k]-n6s[k])/max(n6s[k],1e-30) for k in pre)
        post=[k for k in common if k>100]
        dpost=max(abs(y[k]-n6s[k])/max(n6s[k],1e-30) for k in post) if post else None
        gpost=gn[100:]; mpost=[m for m in mx[100:] if m is not None]
        ends[a]=np.array(r['per_prompt']['held_logp_end'])
        cw=r['class_weights']
        print(f"{a:8s} switch={r['switch']} cw={cw} cfg bal={r['config']['balance']} cfgcw={r['config']['class_weight']} | pre-switch max rel diff vs N6 {dpre:.2e}, post {dpost if dpost is None else f'{dpost:.2e}'} | gradnorm pre[90:100] {gn[90:100].max():.2e} post: zero-steps {(gpost==0).sum()}/{len(gpost)} max {gpost.max():.2e} | mixed post nonzero {sum(m>0 for m in mpost)}/{len(mpost)} | Yes600 {y[600]:.4g} y500 {y[500]:.4g}")
    for a in ("balance","cw1","KLsw","pass4"):
        d=np.abs(ends[a]-ends['control']); print("  held_logp_end vs control",a,"max abs diff",d.max(),"n diff",(d>0).sum())
    # n6 vs control at 500 per-item equality
    print("  N6 s end vs control 500:", n6s[500], {l['step']:l['held']['1']['mean'] for l in R["_".join((V,'T600',f's{s}'))]['log']}[500])

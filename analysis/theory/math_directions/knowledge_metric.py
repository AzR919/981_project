"""Test the prior-knowledge metric on saved runs (suite O warm-start grid on codes, and the grader).
Metric from the two-prompt model: K - log(skew odds), K = u0 + c*s0, where u0, s0 are the mean
log-odds of the correct answer on majority and minority training prompts when RL starts.
Usage: python knowledge_metric.py ~/rlvr-data"""
import json,gzip,glob,sys,os,re
import numpy as np
base=os.path.expanduser(sys.argv[1])
def logit_from_logp(lp):
    lp=np.minimum(np.array(lp,float),-1e-12); return lp-np.log1p(-np.exp(lp))
def load(pattern,dirs):
    out={}
    for d in dirs:
        for f in glob.glob(os.path.join(base,d,'**',pattern),recursive=True):
            r=json.load(gzip.open(f,'rt'))
            if 'log' not in r or not r.get('per_prompt'): continue
            c=r['config']; pp=r['per_prompt']
            if not pp.get('train_logp_start'): continue
            cls=np.array(pp['train_cls']); lg=logit_from_logp(pp['train_logp_start']); hc=np.array(pp['held_cls']); hl=logit_from_logp(pp['held_logp_start'])
            end=r['log'][-1]['held']['1']['mean']
            out[(os.path.basename(f))]=dict(name=os.path.basename(f),m=c['m'],seed=c['seed'],ws=(r.get('warm') or {}).get('steps',0),
                u0=lg[cls==0].mean(),s0=lg[cls==1].mean(),hu0=hl[hc==0].mean(),hs0=hl[hc==1].mean(),
                pmin=np.exp(np.array(pp['held_logp_start'])[hc==1]).mean(),pmaj=np.exp(np.array(pp['held_logp_start'])[hc==0]).mean(),
                s0_low=np.percentile(lg[cls==1],10),end=end,kept=end>=1e-3)
    return list(out.values())
def best_bar(x,y):
    """best single threshold: predict kept iff x >= t. returns accuracy count and t"""
    xs=np.sort(np.unique(x)); cands=np.concatenate([[xs[0]-1],(xs[:-1]+xs[1:])/2,[xs[-1]+1]])
    acc=[((x>=t)==y).sum() for t in cands]; i=int(np.argmax(acc)); return acc[i],cands[i]
def loo_groups(X,y,groups,fit):
    """leave one group out: fit on the rest, count correct on the held-out group"""
    ok=0
    for g in np.unique(groups):
        tr=groups!=g; pred=fit(X[tr],y[tr])(X[~tr]); ok+=(pred==y[~tr]).sum()
    return ok
def report(rows,title):
    m=np.array([r['m'] for r in rows]); y=np.array([r['kept'] for r in rows]); lo=np.log(m/(1-m))
    u0=np.array([r['u0'] for r in rows]); s0=np.array([r['s0'] for r in rows]); pmin=np.array([r['pmin'] for r in rows])
    print("\n== %s: %d runs, %d kept"%(title,len(rows),y.sum()))
    feats={'minority success alone (the report\'s bar)':pmin,
           'minority log-odds s0':s0,
           's0 - log skew odds':s0-lo,
           'u0 + s0 - log skew odds (c=1)':u0+s0-lo,
           'u0 - log skew odds (majority only)':u0-lo}
    for k,x in feats.items():
        a,t=best_bar(x,y)
        cv=loo_groups(x,y,m,lambda xt,yt:(lambda t:(lambda xx:xx>=t))(best_bar(xt,yt)[1]))
        print("   %-44s in-sample %3d of %d (bar %.2f);  leave-one-skew-out %3d of %d"%(k,a,len(y),t,cv,len(y)))
    # fitted weight c
    best=(0,None)
    for c in np.arange(0,4.01,0.1):
        a,t=best_bar(u0+c*s0-lo,y)
        if a>best[0]: best=(a,(c,t))
    def fitc(Xt,yt):
        b=(0,None)
        for c in np.arange(0,4.01,0.1):
            a,t=best_bar(Xt[:,0]+c*Xt[:,1]-Xt[:,2],yt)
            if a>b[0]: b=(a,(c,t))
        c,t=b[1]; return lambda XX:(XX[:,0]+c*XX[:,1]-XX[:,2])>=t
    X=np.stack([u0,s0,lo],1); cv=loo_groups(X,y,m,fitc)
    print("   %-44s in-sample %3d of %d (c=%.1f, bar %.2f);  leave-one-skew-out %3d of %d"%('u0 + c*s0 - log skew odds (c fitted)',best[0],len(y),best[1][0],best[1][1],cv,len(y)))
    return rows
codes=[r for r in load('high_m*_grpo_adam1e-06*_s[0-9].json.gz',['ok']) if re.fullmatch(r'high_m[0-9.]+_grpo_adam1e-06(_ws\d+)?_s\d\.json\.gz',r['name'])]
report(codes,"codes, warm-start grid, all 5 skews")
report([r for r in codes if r['m'] in (0.8,0.9,0.95) and r['ws']>0],"codes, the 54 runs of the report's test (m 0.8, 0.9, 0.95; warm start > 0)")
print("\nper cell (codes): m, warm steps: u0, s0 (mean over seeds), kept")
for m in (0.7,0.8,0.9,0.95,0.99):
    for ws in (0,5,10,15,20,30,40):
        c=[r for r in codes if r['m']==m and r['ws']==ws]
        if c: print("   m=%.2f ws=%2d  u0=%5.2f s0=%5.2f  u0+s0-logodds=%6.2f  kept %d of %d"%(m,ws,np.mean([r['u0'] for r in c]),np.mean([r['s0'] for r in c]),np.mean([r['u0']+r['s0'] for r in c])-np.log(m/(1-m)),sum(r['kept'] for r in c),len(c)))

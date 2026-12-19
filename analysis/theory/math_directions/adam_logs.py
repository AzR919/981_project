"""Compare the Adam second-moment prediction with the logged pre-clip gradient norms.
95% grader, Qwen2.5-0.5B, Adam 1e-6 (beta2 0.999), seeds 0-8, with and without clipping at norm 1.
Usage: python adam_logs.py ~/rlvr-data"""
import json,gzip,glob,sys,os
import numpy as np
base=os.path.expanduser(sys.argv[1]); B2=0.999
def load(pat):
    out={}
    for d in ('q','qx','lit'):
        for f in glob.glob(os.path.join(base,d,'*','*',pat)):
            r=json.load(gzip.open(f,'rt')); out[r['config']['seed']]=r
    return out
runs={'none':load('ver_m0.95_grpo_adam1e-06_ref_T600_s*.json.gz'),'clip1':load('ver_m0.95_grpo_adam1e-06_ref_clip1_T600_s*.json.gz')}
def proxy(g,clip):
    """relative Adam step: used gradient norm / sqrt(bias-corrected second moment of the used norm)"""
    used=np.minimum(g,clip); v=0; s=[]
    for t,x in enumerate(used,1):
        v=B2*v+(1-B2)*x*x; s.append(x/np.sqrt(v/(1-B2**t)) if v>0 else 0.0)
    return used,np.array(s)
rows=[]
print("arm   seed  end      g[1..5] pre-clip                   first g<1   relative step s_t: median over steps        sum s_t   Yes(log10) at 25/50/100/600")
print("                                                                     5-24    25-99   100-599                  5-599")
for arm in ('none','clip1'):
    for s in sorted(runs[arm]):
        r=runs[arm][s]; g=np.array([x if x is not None else 0.0 for x in r['per_step']['grad_norm']],float)
        used,st=proxy(g,1.0 if arm=='clip1' else np.inf)
        ev={e['step']:e for e in r['log']}; y=lambda k:ev[k]['held']['1']['mean_log10']
        end=ev[600]['held']['1']['mean']; first=int(np.argmax(g<1))+1 if (g<1).any() else -1
        med=lambda a,b:np.median(st[a-1:b-1])
        rows.append((arm,s,end,g,st,r))
        print("%-5s %d   %-7s %-36s %5d      %.3f   %.3f   %.3f                  %7.1f   %.1f / %.1f / %.1f / %.1f"%(arm,s,'kept' if end>=0.5 else 'lost',
              ' '.join('%.0f'%x for x in g[:5]),first,med(5,25),med(25,100),med(100,600),st[4:].sum(),y(25),y(50),y(100),y(600)))
# prediction of the note: after a spike g_max, a later gradient g moves the weights by about g*sqrt(t)/g_max of a nominal step
print("\ncheck of the formula s_t ~ g_t*sqrt(t)/g_rms(first steps), unclipped runs, at t=10,25,50,100:")
for arm,s,end,g,st,r in rows:
    if arm!='none': continue
    out=[]
    for t in (10,25,50,100):
        pred=g[t-1]*np.sqrt(t)/np.sqrt((g[:t]**2).sum()); out.append("%.3f/%.3f"%(st[t-1],pred))
    print("  seed %d  s_t / predicted: %s   g_t there: %s"%(s,'  '.join(out),' '.join('%.2g'%g[t-1] for t in (10,25,50,100))))
json.dump({f"{a}_{s}":{'end':e,'g':g.tolist(),'s':st.tolist(),'mixed_min':r['per_step']['mixed_minority'],'mixed_maj':r['per_step']['mixed_majority'],
          'held_yes_log10':[x['held']['1']['mean_log10'] for x in r['log']],'held_no_log10':[x['held']['0']['mean_log10'] for x in r['log']]} for a,s,e,g,st,r in rows},open('adam_logs.json','w'))

# ---- the decision window (steps 5-10) and what happens after it
B1=0.9
def window(g,clip):
    u=np.minimum(g,clip); _,s=proxy(g,clip); share=[]
    for t in range(1,11):
        w=B1**(t-np.arange(1,t+1))*u[:t]; share.append(w[:4].sum()/w.sum() if w.sum()>0 else np.nan)
    return s[4:10],np.array(share[4:10])
print("\nratio of pre-clip norms clip1/none, steps 1-6, seeds 0-8:")
G={(a,s):g for a,s,e,g,st,r in rows}
for t in range(6): print("  step %d: %s"%(t+1,' '.join('%.2f'%(G[('clip1',s)][t]/G[('none',s)][t]) for s in range(9))))
for arm,clip in (('none',np.inf),('clip1',1.0)):
    S=np.array([window(G[(arm,s)],clip)[0] for s in range(9)]); H=np.array([window(G[(arm,s)],clip)[1] for s in range(9)])
    print("%-5s steps 5-10: relative step median %.2f (range %.2f-%.2f); share of steps 1-4 in the momentum, by norm: %s"%(arm,np.median(S[S>0]),S[S>0].min(),S[S>0].max(),np.round(np.nanmedian(H,0),2)))
lost=[x for x in rows if x[2]<.5]; kept=[x for x in rows if x[2]>=.5]
print("lost runs: %d; with a zero gradient at every step after 12: %d"%(len(lost),sum(1 for x in lost if x[3][12:].max()==0)))
print("kept runs: %d; steps with a non-zero gradient after step 12: %s"%(len(kept),sorted(int((x[3][12:]>0).sum()) for x in kept)))
print("kept runs: deepest held-out Yes (mean log10) at an evaluation: %s"%sorted(round(min(e['held']['1']['mean_log10'] for e in x[5]['log']),1) for x in kept))
for a,s,e,g,st,r in rows:
    if a=='none' and e>=.5:
        idx=np.nonzero(g[12:]>0)[0]+12
        print("unclipped kept run (seed %d): later non-zero gradients at steps %d-%d, relative step median %.2f (range %.2f-%.2f)"%(s,idx[0]+1,idx[-1]+1,np.median(st[idx]),st[idx].min(),st[idx].max()))

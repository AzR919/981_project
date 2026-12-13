import gzip,json,glob,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser('~/rlvr-data/n6/*/*.json.gz')):
    r=json.load(gzip.open(f,'rt')); R[r['name']]=r
def ba(lp,cls,strict=True):
    p=np.exp(np.array(lp)); cls=np.array(cls)
    return np.mean([np.mean(p[cls==c]>0.5) if strict else np.mean(~(p[cls==c]<0.5)) for c in (0,1)])
ties=0
for n in sorted(R):
    r=R[n]; pp=r['per_prompt']; log=r['log']
    s={l['step']:l['held']['1']['mean'] for l in log}
    no={l['step']:l['held']['0']['mean'] for l in log}
    b0=ba(pp['held_logp_start'],pp['held_cls']); b1=ba(pp['held_logp_end'],pp['held_cls'])
    b1rd=1-(log[-1]['held']['0']['below_half']+log[-1]['held']['1']['below_half'])/2
    t=sum(abs(x-np.log(0.5))<1e-9 for x in pp['held_logp_end']); ties+=t
    ystep={k:round(v,3) if v>1e-3 else float('%.1g'%v) for k,v in s.items() if k in (5,10,50,100,150,200,250,300,400,500)}
    tsrc=pp['train_src']; hsrc=pp['held_src']
    dup=len(tsrc)-len(set(tsrc)); ov=len(set(tsrc)&set(hsrc))
    push=r.get('push') or {}
    c=push.get('0',{}); 
    print(n.replace('_adam1e-06',''), 'cnt',r['counts'],'ba0 %.3f ba1 %.3f rd %.3f ties %d dup %d ov %d'%(b0,b1,b1rd,t,dup,ov), 'c',{k:round(v,3) for k,v in c.items() if isinstance(v,(int,float))}, ystep, 'NOend %.4f'%no[max(no)])
print('ties',ties)

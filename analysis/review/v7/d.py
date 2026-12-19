import gzip,json,glob,os,numpy as np
def L(p):
    return {json.load(gzip.open(f,'rt'))['name']:json.load(gzip.open(f,'rt')) for f in glob.glob(os.path.expanduser(p))}
D=L('~/rlvr-data/rd/*/ver_*T3000*.json.gz'); N=L('~/rlvr-data/n6/*/ver_m0.9*_ref_T500*.json.gz'); N.update(L('~/rlvr-data/n6/*/ver_m0.99_grpo_adam1e-06_cw1_ref_T500*.json.gz'))
for n,r in sorted(D.items()):
    y={l['step']:l['held']['1']['mean'] for l in r['log']}; ks=sorted(y)
    nn=n.replace('T3000','T500'); n6=N.get(nn)
    diff=None
    if n6:
        y6={l['step']:l['held']['1']['mean'] for l in n6['log']}
        com=[k for k in y6 if k in y]; bad=[k for k in com if abs(y[k]-y6[k])>1e-9*max(1,y6[k])]
        diff=(len(com),bad[:3], [(k,y6[k],y[k]) for k in bad[:2]])
    after100=[y[k] for k in ks if k>=100]
    print(n,'evalevery',r['config']['eval_every'],'dense',r['config']['dense'],'| min>=100 %.3g at %d'%(min(after100), [k for k in ks if k>=100][int(np.argmin(after100))]),'| vs N6',diff)
    # coarse trajectory every 100
    print('   ',' '.join(f"{k}:{y[k]:.2g}" for k in ks if k%100==0 and (k<=1200 or k%500==0)))
    l=r['log'][-1]; print('    end bal acc %.3f No mean %.3f'%(1-(l['held']['0']['below_half']+l['held']['1']['below_half'])/2, l['held']['0']['mean']))

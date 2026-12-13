import gzip,json,glob,os,numpy as np
for f in sorted(glob.glob(os.path.expanduser('~/rlvr-data/rd/*/ver_*T3000*.json.gz'))):
    r=json.load(gzip.open(f,'rt')); ps=r['per_step']; g=np.array(ps['grad_norm'])
    mm=np.array([np.nan if v is None else v for v in ps['mixed_minority']]); mx=np.array([np.nan if v is None else v for v in ps['mixed']])
    nz=np.nonzero(g)[0]+1
    print(r['name'], 'nonzero-grad steps:',len(nz),'last nonzero',nz.max() if len(nz) else None)
    if 's1' in r['name'] or 'cw1_ref_T3000_s0' in r['name']:
        for a,b in ((800,1000),(1000,1200),(300,3000)):
            seg=nz[(nz>a)&(nz<=b)]
            print('   steps %d-%d nonzero grads %d, mixed groups (share>0) %d'%(a,b,len(seg),np.sum(mx[a:b]>0)))

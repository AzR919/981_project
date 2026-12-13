import gzip,json,glob,os,numpy as np
cases={'ver_m0.9_grpo_adam1e-06_ref_T3000_s1':(700,1000),'ver_m0.99_grpo_adam1e-06_cw0.5_ref_T500_s2':(250,400),
 'ver_m0.95_grpo_adam1e-06_cw0.5_ref_T500_s0':(50,150),'ver_m0.99_grpo_adam1e-06_cw1_ref_T500_s0':(90,150),'ver_m0.99_grpo_adam1e-06_cw1_ref_T3000_s1':(950,1200)}
for n,(a,b) in cases.items():
    f=glob.glob(os.path.expanduser(f'~/rlvr-data/*/*/{n}.json.gz'))[0]; r=json.load(gzip.open(f,'rt')); ps=r['per_step']
    g=np.array(ps['grad_norm']); 
    he={l['step']:round(l['held']['1']['mean'],3) for l in r['log'] if a-100<=l['step']<=b+50}
    tr={l['step']:round(l['train']['1']['mean'],3) for l in r['log'] if a-100<=l['step']<=b+50}
    print(n,'held Yes',he,'train Yes',tr)
    idx=[i for i in range(a-1,b) if g[i]>0]
    prev=None; out=[]
    for i in idx:
        gap=(i-prev) if prev is not None else None
        out.append(f"s{i+1}:g={g[i]:.2g},gap={gap},mixMaj={ps['mixed_majority'][i] if ps['mixed_majority'][i] is None else round(ps['mixed_majority'][i],3)},mixMin={ps['mixed_minority'][i] if ps['mixed_minority'][i] is None else round(ps['mixed_minority'][i],3)}")
        prev=i
    print('   nonzero steps in window:',len(idx)); print('   '+'\n   '.join(out[:40]))

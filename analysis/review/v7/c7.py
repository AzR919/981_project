import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/*.json.gz"):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
C="high_m0.95_grpo_adam1e-06"
for t in ["","sw300-balance","sw300-G64","sw300-cw1","sw300-kl1forwardkl-refswitch","sw300-advrlookpassk4"]:
  out=[]
  for s in range(3):
    r=R["_".join(x for x in (C,t,"T1500",f"s{s}") if x)]; ps=r["per_step"]; g=np.array(ps["grad_norm"])
    mm=np.array([np.nan if v is None else v for v in ps["mixed_minority"]],float)
    out.append((int(np.sum(g[300:]>0)), int(np.nansum(mm[300:]>0))))
  print(t or "control", "(nonzero-grad steps, steps with a mixed minority group) after switch per seed:",out)

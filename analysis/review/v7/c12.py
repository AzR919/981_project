import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/ok")+"/**/*.json.gz",recursive=True):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
ba=lambda l: sum(1-l["held"][c]["below_half"] for c in "01")/2
for m in (0.95,0.99):
  for w in (0,5,10,20):
    out=[]
    for s in range(3):
      r=R[f"ver_m{m:g}_grpo_adam1e-06_ref"+(f"_ws{w}" if w else "")+f"_T500_s{s}"]; L=r["log"]
      b0=r["base_before_warm"]
      bb=(sum(1-b0["held"][c]["below_half"] for c in "01")/2) if b0 else None
      out.append(f"Yes0 {L[0]['held']['1']['mean']:.2f} No0 {L[0]['held']['0']['mean']:.2f} BA0 {ba(L[0]):.2f} baseBA {bb if bb is None else round(bb,2)} | end Yes {L[-1]['held']['1']['mean']:.2g} BAend {ba(L[-1]):.2f}")
    print(m,w," || ".join(out))
G={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/*.json.gz"):
    r=json.load(gzip.open(f,"rt")); G[r["name"]]=r
for t in ["reverse1_reset250","rloo_k4","forward0.03"]:
  r=G[f"high_m0.95_grpo_adam1e-06_{t}_T10000_s0"]; g=np.array(r["per_step"]["grad_norm"])
  print(t,"median gn after 1000 %.3g ; frac >1: %.3f"%(np.median(g[1000:]),np.mean(g[1000:]>1)))

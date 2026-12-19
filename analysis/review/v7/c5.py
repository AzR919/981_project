import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/*.json.gz"):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
C="high_m0.95_grpo_adam1e-06"
for t in ["reverse1_off250","warm0.9","cw1"]:
  for s in range(3):
    r=R[f"{C}_{t}_T10000_s{s}"]; g=np.array(r["per_step"]["grad_norm"]); ps=r["per_step"]
    nz=[i+1 for i in range(len(g)) if g[i]>0 and i+1>500]
    print(t,s,"nonzero steps >500:",[(k,"%.2g"%g[k-1],ps["mixed_minority"][k-1],ps["mixed_majority"][k-1]) for k in nz])
r=R[f"{C}_reverse1_off250_T10000_s2"]
print("offKL s2 log around fall:")
for l in r["log"]:
    if 6000<=l["step"]<=7300 or l["step"] in (250,300,400,500,1000,2000,3000,4000,5000):
        h=l["held"];t=l["train"]
        print(l["step"],"held min mean %.3g mean_log10 %.2f min %.2g | maj mean %.6f maj min %.3g | train min mean %.3g maj %.6f | loss %s gn %s"%(h["1"]["mean"],h["1"]["mean_log10"],h["1"]["min"],h["0"]["mean"],h["0"]["min"],t["1"]["mean"],t["0"]["mean"],l.get("loss"),l.get("grad_norm")))

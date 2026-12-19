import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/*.json.gz"):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
C="high_m0.95_grpo_adam1e-06"
def ser(r,c,part="held",key="mean"): return {l["step"]:l[part][str(c)][key] for l in r["log"]}
D={"fwd0.03":"forward0.03","fwd0.1":"forward0.1","pass4":"rloo_k4","warm":"warm0.9","offKL":"reverse1_off250","reset":"reverse1_reset250","cw1":"cw1"}
print("arm seed | nonzero-grad frac steps 501-10000 | mixed share mean | min held minority after 1000 | train minority min after 1000")
for a,t in D.items():
    for s in range(3):
        r=R[f"{C}_{t}_T10000_s{s}"]; g=np.array(r["per_step"]["grad_norm"])
        mix=r["per_step"].get("mixed")
        h=ser(r,1); tr=ser(r,1,"train")
        print(a,s,"%.3f"%np.mean(g[500:]>0), "%.4f"%np.mean(mix[500:]) if mix else None, "%.2g"%min(v for k,v in h.items() if k>=1000),"%.2g"%min(v for k,v in tr.items() if k>=1000), "len per_step",len(g))
# cw1 early
for s in range(3):
    r=R[f"{C}_cw1_T10000_s{s}"]; h=ser(r,1); c0=R[f"{C}_T1500_s{s}"]; h0=ser(c0,1)
    print("cw1 s",s,"minority",[ "%d:%.2g"%(k,h[k]) for k in sorted(h) if k<=300], "| plain",["%d:%.2g"%(k,h0[k]) for k in (25,50,75,100)])

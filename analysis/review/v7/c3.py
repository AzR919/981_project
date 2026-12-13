import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/*.json.gz"):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
C="high_m0.95_grpo_adam1e-06"
def ser(r,c,part="held"): return {l["step"]:l[part][str(c)]["mean"] for l in r["log"]}
for s in range(3):
    ctl=R[f"{C}_T1500_s{s}"]; g=np.array(ctl["per_step"]["grad_norm"])
    print(f"s{s} control grad_norm: zero-frac steps1-300 {np.mean(g[:300]==0):.2f}, last nonzero before 300: {max([i+1 for i in range(300) if g[i]>0],default=None)}; steps 250-300 nonzero count {np.sum(g[249:300]>0)}; median 1-50 {np.median(g[:50]):.3g} median 250-300 {np.median(g[249:300]):.3g}")
    mix=ctl["per_step"].get("mixed"); 
    if mix: print("   mixed share mean 1-50 %.3f 250-300 %.4f 300-1500 %.4f"%(np.mean(mix[:50]),np.mean(mix[249:300]),np.mean(mix[300:])))
    mn=ctl["per_step"].get("mixed_minority");print("   mixed minority 250-300 %.4f, 300-1500 %.5f"%(np.nanmean(np.array(mn[249:300],float)),np.nanmean(np.array(mn[300:],float))))
# check pre-switch identity
for tag in ["sw300-balance","sw300-guided","sw300-dose0.1","sw300-cw1"]:
    for s in range(3):
        a=ser(R[f"{C}_T1500_s{s}"],1); b=ser(R[f"{C}_{tag}_T1500_s{s}"],1)
        same=all(a[k]==b[k] for k in a if k<=300)
        print(tag,s,"pre-switch identical to control:",same)
# balance seed1 trajectory
r=R[f"{C}_sw300-balance_T1500_s1"]; h=ser(r,1); t=ser(r,1,"train"); g=r["per_step"]["grad_norm"]; mm=r["per_step"]["mixed_minority"]
print("balance s1 held/train minority:")
for k in sorted(h):
    if 280<=k<=900 and (k%25==0 or k<=340): print(k,"%.2e %.2e"%(h[k],t[k]))
gn=np.array(g); print("balance s1 grad_norm nonzero steps 301-900:", [i+1 for i in range(300,900) if gn[i]>0][:60])
print("mixed minority >0 steps 301-900:",[i+1 for i in range(300,900) if mm[i] and mm[i]>0][:60])

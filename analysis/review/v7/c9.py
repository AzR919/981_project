import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/ok")+"/**/*.json.gz",recursive=True):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
for n in ["high_m0.8_grpo_lion1e-06_T3000_s1","high_m0.95_grpo_lion1e-06_T3000_s1","high_m0.8_grpo_adam1e-06_T3000_s0","high_m0.8_grpo_sgd0.0001_T3000_s0"]:
    r=R[n]; g=np.array(r["per_step"]["grad_norm"]); nz=np.nonzero(g)[0]+1
    print(n,"nonzero grad steps total",len(nz),"last few",nz[-8:].tolist())
    print("   held minority log10:",[(l["step"],round(l["held"]["1"]["mean_log10"],1)) for l in r["log"] if l["step"]%250==0 or l["step"] in (1,5,10,20)])
    print("   train minority mean log10:",[(l["step"],"%.1e"%l["train"]["1"]["mean"]) for l in r["log"] if l["step"]%500==0])

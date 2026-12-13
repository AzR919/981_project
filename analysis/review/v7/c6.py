import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/*.json.gz"):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
C="high_m0.95_grpo_adam1e-06"
r=R[f"{C}_reverse1_off250_T10000_s0"]
print([(l["step"],"%.2g"%l["held"]["1"]["mean"]) for l in r["log"] if l["step"]<=800])
for s in range(3):
  r=R[f"{C}_reverse1_off250_T10000_s{s}"]; h={l["step"]:l["held"]["1"]["mean"] for l in r["log"]}
  k=[k for k in sorted(h) if k>=250 and h[k]>=0.99]; print("offKL s",s,"first >=0.99 after 250:",k[:1], "val@200,300",h[200],h[300])
# grad norm at hit steps vs early, balance s1
r=R[f"{C}_sw300-balance_T1500_s1"]; g=np.array(r["per_step"]["grad_norm"])
print("balance s1 early gn median(nonzero, steps1-50) %.3g ; hit-steps gn"%np.median(g[:50][g[:50]>0]), [ "%d:%.3g"%(i,g[i-1]) for i in (481,704,721,727,758,761,806)])
# guided/dose: steps to 0.5 and gn after switch
for t in ["sw300-guided","sw300-dose0.1","sw300-dose1","sw300-kl0.1forward"]:
  for s in range(3):
    r=R[f"{C}_{t}_T1500_s{s}"]; g=np.array(r["per_step"]["grad_norm"]); 
    print(t,s,"gn 301-305",["%.3g"%x for x in g[300:305]], "gn early nonzero median %.3g"%np.median(g[:50][g[:50]>0]))

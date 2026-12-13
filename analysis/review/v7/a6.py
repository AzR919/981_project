import pickle,numpy as np
from scipy.stats import spearmanr
R=pickle.load(open("R.pkl","rb"))
def nm(m,rule="grpo",kl=False,s=0): return f"mcq_m{m:g}_{rule}_adam1e-06_K4"+("_forward0.03" if kl else "")+f"_s{s}"
mino=lambda e: np.mean([e["held"][str(c)]["mean"] for c in (1,2,3)])
for rule,ms in (("grpo",(0.25,0.5,0.7,0.9,1.0)),("sft",(0.25,0.5,0.7,0.9))):
  print(rule,[round(np.mean([mino(R[nm(m,rule,s=s)]["log"][-1]) for s in range(3)]),4) for m in ms])
xs=[];ys=[]
for m in (0.25,0.5,0.7,0.9,1.0):
  for s in range(3):
    r=R[nm(m,s=s)]; xs.append(m); ys.append(mino(r["log"][-1])-mino(r["log"][0]))
print("spearman with ties",spearmanr(xs,ys))
# excluding m=1
print("spearman excl m=1",spearmanr(xs[:12],ys[:12]))
# GRPO - SFT gap per m per seed
for m in (0.25,0.5,0.7,0.9):
  print("gap sft-grpo",m,[round(mino(R[nm(m,'sft',s=s)]["log"][-1])-mino(R[nm(m,s=s)]["log"][-1]),3) for s in range(3)])

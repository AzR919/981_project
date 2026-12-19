import pickle,numpy as np
R=pickle.load(open("R.pkl","rb"))
def nm(m,rule="grpo",kl=False,s=0): return f"mcq_m{m:g}_{rule}_adam1e-06_K4"+("_forward0.03" if kl else "")+f"_s{s}"
mino=lambda e: np.mean([e["held"][str(c)]["mean"] for c in (1,2,3)])
arate=lambda e: np.mean([e["held_dist"][str(c)][0] for c in (1,2,3)])
pts=[]
for rule,kl,ms in (("grpo",False,(0.25,0.5,0.7,0.9,1.0)),("sft",False,(0.25,0.5,0.7,0.9)),("grpo",True,(0.5,0.7,0.9))):
  for m in ms:
    for s in range(3):
      r=R[nm(m,rule,kl,s)]; e0,e1=r["log"][0],r["log"][-1]
      # also "prior-free": among minority prompts, prob of correct among B,C,D only? and argmax acc
      pp=r["per_prompt"]; 
      pts.append((rule+("kl" if kl else ""),m,s,arate(e1),mino(e1),mino(e1)/(1-arate(e1)),e1["held"]["0"]["mean"]))
for p in pts: print("%-7s m=%.2f s%d Arate %.3f mino %.3f mino/(1-Arate) %.3f A %.3f"%p)

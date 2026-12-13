import pickle,numpy as np
R=pickle.load(open("R.pkl","rb"))
def nm(m,rule="grpo",kl=False,s=0): return f"mcq_m{m:g}_{rule}_adam1e-06_K4"+("_forward0.03" if kl else "")+f"_s{s}"
mino=lambda e: np.mean([e["held"][str(c)]["mean"] for c in (1,2,3)])
ar=lambda e: np.mean([e["held_dist"][str(c)][0] for c in (1,2,3)])
for rule,ms in (("grpo",(0.25,0.5,0.7,0.9)),("sft",(0.25,0.5,0.7,0.9))):
  for m in ms:
    w=[];w0=[]
    for s in range(3):
      e0,e1=R[nm(m,rule,s=s)]["log"][0],R[nm(m,rule,s=s)]["log"][-1]
      w.append(1-ar(e1)-mino(e1)); w0.append(1-ar(e0)-mino(e0))
    print(rule,m,"wrong non-A mass start",np.round(w0,3),"end",np.round(w,3))

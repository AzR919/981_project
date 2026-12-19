import pickle,numpy as np
R=pickle.load(open("R.pkl","rb"))
def nm(m,rule="grpo",kl=False,s=0): return f"mcq_m{m:g}_{rule}_adam1e-06_K4"+("_forward0.03" if kl else "")+f"_s{s}"
def tr(r):
    pp=r["per_prompt"]; return np.array(pp["train_cls"]),np.exp(np.array(pp["train_logp_start"])),np.exp(np.array(pp["train_logp_end"])),np.array(pp["train_qid"]),np.array(pp["train_src"])
print("stuck table: m rule s | A all [A start>=.1] | BCD all [BCD>=.1]")
for rule,kl,ms in (("grpo",False,(0.25,0.5,0.7,0.9)),("sft",False,(0.25,0.5,0.7,0.9)),("grpo",True,(0.5,0.7,0.9))):
  for m in ms:
    row=[]
    for s in range(3):
      c,p0,p1,q,src=tr(R[nm(m,rule,kl,s)])
      A=c==0;M=c>0
      f=lambda sel:(p1[sel]<0.01).mean()
      row.append(f"{f(A):.3f}[{f(A&(p0>=.1)):.3f}] {f(M):.3f}[{f(M&(p0>=.1)):.3f}]")
    print(rule,kl,m," | ".join(row))
# mixed minority last 200 steps
print("mixed_minority last 200 steps (steps 801-1000)")
for kl in (False,True):
 for m in (0.25,0.5,0.7,0.9):
  try:
   out=[]
   for s in range(3):
    ps=R[nm(m,"grpo",kl,s)]["per_step"]
    mm=np.array([np.nan if v is None else v for v in ps["mixed_minority"]],float)
    mj=np.array([np.nan if v is None else v for v in ps["mixed_majority"]],float)
    out.append(f"min {np.nanmean(mm[-200:]):.4f} max {np.nanmax(mm[-200:]):.3f} maj {np.nanmean(mj[-200:]):.3f}")
   print(kl,m,out)
  except KeyError: pass

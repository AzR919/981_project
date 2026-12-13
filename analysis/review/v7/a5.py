import pickle,numpy as np
R=pickle.load(open("R.pkl","rb"))
def nm(m,rule="grpo",kl=False,s=0): return f"mcq_m{m:g}_{rule}_adam1e-06_K4"+("_forward0.03" if kl else "")+f"_s{s}"
for m in (0.25,0.5,0.7,0.9):
  out=[]
  for L in (1,2,3):
    k=n=0;st=[];hi=0;nhi=0
    for s in range(3):
      pp=R[nm(m,s=s)]["per_prompt"]; c=np.array(pp["train_cls"]); p0=np.exp(np.array(pp["train_logp_start"])); p1=np.exp(np.array(pp["train_logp_end"]))
      sel=c==L; k+=(p1[sel]<0.01).sum(); n+=sel.sum(); st+=list(p0[sel])
      s2=sel&(p0>=0.1); hi+=(p1[s2]<0.01).sum(); nhi+=s2.sum()
    out.append(f"{'BCD'[L-1]}: start {np.mean(st):.2f} stuck {k/n:.2f} [>=.1: {hi/nhi:.2f}] n{n}")
  print(m," | ".join(out))
# held-out per letter end (GRPO m=0.9) recomputed already. Held-out confident/weak by source & by letter at m=0.7/0.9
def lo(p): p=np.clip(p,1e-12,1-1e-12); return np.log(p/(1-p))
for m in (0.7,0.9):
  for s in range(3):
    pp=R[nm(m,s=s)]["per_prompt"]; c=np.array(pp["held_cls"]); p0=np.exp(np.array(pp["held_logp_start"])); p1=np.exp(np.array(pp["held_logp_end"])); src=np.array(pp["held_src"]); q=np.array(pp["held_qid"])
    M=c>0; conf=M&(p0>=.9); weak=M&(p0>=.5)&(p0<.9)
    res=[]
    for nmx,sr in (("easy","easy"),("chal","challenge")):
      a=conf&(src==sr); b=weak&(src==sr)
      res.append(f"{nmx}: conf lost {(p1[a]<.5).mean():.2f}(n{a.sum()}) weak lost {(p1[b]<.5).mean():.2f}(n{b.sum()})")
    # unique questions
    res.append(f"unique Qs conf {len(set(q[conf]))} weak {len(set(q[weak]))}; median dlogodds conf {np.median(lo(p1[conf])-lo(p0[conf])):.1f} weak {np.median(lo(p1[weak])-lo(p0[weak])):.1f}; share conf end p>1-1e-6 {(p1[conf]>1-1e-6).mean():.2f}")
    # per-question aggregated: share of questions (with >=1 conf rotation) lost
    print(m,s," ; ".join(res))
# training-set confident lost (start>=0.9, end<0.5) minority
for m in (0.25,0.5,0.7,0.9):
  v=[]
  for s in range(3):
    pp=R[nm(m,s=s)]["per_prompt"]; c=np.array(pp["train_cls"]); p0=np.exp(np.array(pp["train_logp_start"])); p1=np.exp(np.array(pp["train_logp_end"]))
    sel=(c>0)&(p0>=.9); v.append(f"{(p1[sel]<.5).mean():.3f}/{(p1[sel]<.01).mean():.3f}")
  print("train confident lost(<.5)/stuck(<.01)",m,v)
# Easy vs Challenge at m=0.5 GRPO held minority end
for s in range(3):
    pp=R[nm(0.5,s=s)]["per_prompt"]; c=np.array(pp["held_cls"]); p1=np.exp(np.array(pp["held_logp_end"])); src=np.array(pp["held_src"]); M=c>0
    print("m0.5 s",s,"easy",p1[M&(src=='easy')].mean().round(3),"chal",p1[M&(src=='challenge')].mean().round(3))
# check per_prompt held mean equals log class mean
r=R[nm(0.9,s=0)]; pp=r["per_prompt"]; c=np.array(pp["held_cls"]); p1=np.exp(np.array(pp["held_logp_end"]))
print("check", [round(p1[c==k].mean(),4) for k in range(4)], [round(r["log"][-1]["held"][str(k)]["mean"],4) for k in range(4)])

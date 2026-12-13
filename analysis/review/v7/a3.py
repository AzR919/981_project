import pickle,numpy as np
R=pickle.load(open("R.pkl","rb"))
def nm(m,rule="grpo",kl=False,s=0): return f"mcq_m{m:g}_{rule}_adam1e-06_K4"+("_forward0.03" if kl else "")+f"_s{s}"
def tr(r):
    pp=r["per_prompt"]; return np.array(pp["train_cls"]),np.exp(np.array(pp["train_logp_start"])),np.exp(np.array(pp["train_logp_end"])),np.array(pp["train_qid"]),np.array(pp["train_src"])
# nesting check
for s in range(3):
    sets={}
    for m in (0.25,0.5,0.7,0.9):
        c,p0,p1,q,src=tr(R[nm(m,s=s)]); sets[m]=set(q[c>0]); allq=set(q)
    print("seed",s,"sizes",{m:len(v) for m,v in sets.items()},"0.9<=0.7",sets[0.9]<=sets[0.7],"0.7<=0.5",sets[0.7]<=sets[0.5],"0.5<=0.25",sets[0.5]<=sets[0.25])
qs=[set(tr(R[nm(0.5,s=s)])[3]) for s in range(3)]
print("train question overlap across seeds", len(qs[0]&qs[1]),len(qs[0]&qs[2]),len(qs[1]&qs[2]), len(qs[0]|qs[1]|qs[2]))
hq=[set(R[nm(0.5,s=s)]["per_prompt"]["held_qid"]) for s in range(3)]
print("held overlap", len(hq[0]&hq[1]),len(hq[0]&hq[2]),len(hq[1]&hq[2]))
print("train/held overlap", [len(qs[s]&hq[t]) for s in range(3) for t in range(3)])
# same-question start p across m (letter may change)
c5,p05,_,q5,_=tr(R[nm(0.5,s=0)]); c9,p09,_,q9,_=tr(R[nm(0.9,s=0)])
d5=dict(zip(q5,zip(c5,p05)));
same=[(d5[q][0]==c,abs(d5[q][1]-p)) for q,c,p in zip(q9,c9,p09) if c>0]
print("m0.9 minority Qs: same letter at m0.5:",np.mean([a for a,b in same]),"start-p abs diff mean",np.mean([b for a,b in same]))
# stuck by start bin, all m incl 0.25, minority only, pooled seeds
bins=[(0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.01)]
for rule,kl in (("grpo",False),("grpo",True)):
  for m in (0.25,0.5,0.7,0.9):
    try: rr=[R[nm(m,rule,kl,s)] for s in range(3)]
    except KeyError: continue
    out=[]
    for lo,hi in bins:
      k=n=0
      for r in rr:
        c,p0,p1,q,src=tr(r); sel=(c>0)&(p0>=lo)&(p0<hi); k+=(p1[sel]<0.01).sum(); n+=sel.sum()
      out.append(f"{lo:.1f}:{k/n:.2f}({n})")
    print(rule,"kl" if kl else "", m, " ".join(out))
# majority too at m=0.25 (all letters)
out=[]
for lo,hi in bins:
  k=n=0
  for s in range(3):
    c,p0,p1,q,src=tr(R[nm(0.25,s=s)]); sel=(p0>=lo)&(p0<hi); k+=(p1[sel]<0.01).sum(); n+=sel.sum()
  out.append(f"{lo:.1f}:{k/n:.2f}({n})")
print("m0.25 all letters", " ".join(out))
# start-bin standardization: expected stuck at m given m=0.25 minority bin rates
base={}
for lo,hi in bins:
  k=n=0
  for s in range(3):
    c,p0,p1,q,src=tr(R[nm(0.25,s=s)]); sel=(c>0)&(p0>=lo)&(p0<hi); k+=(p1[sel]<0.01).sum(); n+=sel.sum()
  base[lo]=k/n
for m in (0.5,0.7,0.9):
  for s in range(3):
    c,p0,p1,q,src=tr(R[nm(m,s=s)]); M=c>0
    exp=np.mean([base[lo] for p in p0[M] for lo,hi in bins if lo<=p<hi]); obs=(p1[M]<0.01).mean()
    print(f"m={m} s{s}: observed stuck {obs:.3f}, expected from start-bin rates at m=0.25 {exp:.3f}, share of stuck with start<0.1 {((p1[M]<0.01)&(p0[M]<0.1)).sum()/(p1[M]<0.01).sum():.2f}, start mean {p0[M].mean():.3f}")
for s in range(3):
    c,p0,p1,q,src=tr(R[nm(0.25,s=s)]); M=c>0
    print(f"m=0.25 s{s}: stuck {(p1[M]<0.01).mean():.3f}; share of stuck with start<0.1 {((p1[M]<0.01)&(p0[M]<0.1)).sum()/(p1[M]<0.01).sum():.2f}; start<0.1 share {(p0[M]<0.1).mean():.3f}")

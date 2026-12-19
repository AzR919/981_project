import pickle,numpy as np
R=pickle.load(open("R.pkl","rb"))
rng=np.random.default_rng(0)
def logistic(X,y,iters=100):
    b=np.zeros(X.shape[1])
    for _ in range(iters):
        p=1/(1+np.exp(-X@b)); W=p*(1-p)
        H=X.T@(X*W[:,None])+1e-9*np.eye(X.shape[1]); st=np.linalg.solve(H,X.T@(y-p)); b+=st
        if np.abs(st).max()<1e-10: break
    p=1/(1+np.exp(-X@b)); cov=np.linalg.inv(X.T@(X*(p*(1-p))[:,None])+1e-9*np.eye(X.shape[1]))
    return b,np.sqrt(np.diag(cov))
rows=[]
for m in (0.5,0.7,0.9):
  for s in range(3):
    pp=R[f"mcq_m{m:g}_grpo_adam1e-06_K4_s{s}"]["per_prompt"]
    cls=np.array(pp["train_cls"]); p0=np.clip(np.exp(pp["train_logp_start"]),1e-12,1-1e-12); p1=np.exp(pp["train_logp_end"])
    q=np.array(pp["train_qid"]); src=np.array(pp["train_src"])
    for i in np.where(cls>0)[0]:
      rows.append((m,s,np.log(p0[i]/(1-p0[i])),float(p1[i]<0.01),q[i],src[i]=="challenge",cls[i]))
m=np.array([r[0] for r in rows]); s=np.array([r[1] for r in rows]); lo=np.array([r[2] for r in rows]); y=np.array([r[3] for r in rows])
q=np.array([r[4] for r in rows]); ch=np.array([r[5] for r in rows],float); L=np.array([r[6] for r in rows])
print("rows",len(y),"unique qids",len(set(q)),"unique (seed,qid)",len(set(zip(s,q))))
X=np.column_stack([np.ones(len(y)),lo,m]); b,se=logistic(X,y)
print("pooled",b.round(3),"wald 95% halfwidth",(1.96*se).round(3))
# cluster bootstrap by qid
uq=np.array(sorted(set(q))); idx={u:np.where(q==u)[0] for u in uq}
B=[];stars=[]
def star_of(sel):
    bm,_=logistic(np.column_stack([np.ones(sel.sum()),lo[sel]]),y[sel]); return 1/(1+np.exp(bm[0]/bm[1])),bm
for it in range(1000):
    pick=rng.choice(uq,len(uq)); ii=np.concatenate([idx[u] for u in pick])
    bb,_=logistic(X[ii],y[ii]); B.append(bb)
    st=[]
    for mm in (0.5,0.7,0.9):
        sel=ii[m[ii]==mm]; bm,_=logistic(np.column_stack([np.ones(len(sel)),lo[sel]]),y[sel]); st.append(1/(1+np.exp(bm[0]/bm[1])))
    stars.append(st)
B=np.array(B); stars=np.array(stars)
print("cluster-bootstrap (by question) 95% CI: logodds",np.percentile(B[:,1],[2.5,97.5]).round(3),"m",np.percentile(B[:,2],[2.5,97.5]).round(2),"sd ratio vs Wald",(B.std(0)/se).round(2))
for k,mm in enumerate((0.5,0.7,0.9)):
    print("50% point m",mm,"point",round(star_of(m==mm)[0],3),"boot CI",np.percentile(stars[:,k],[2.5,97.5]).round(3),"slope",star_of(m==mm)[1].round(3))
print("P(order 0.5<0.7<0.9) in boot", np.mean((stars[:,0]<stars[:,1])&(stars[:,1]<stars[:,2])))
# per seed 50% points
for ss in range(3):
    print("seed",ss,[round(star_of((m==mm)&(s==ss))[0],3) for mm in (0.5,0.7,0.9)])
# confounds: add challenge and letter dummies, interaction
X2=np.column_stack([np.ones(len(y)),lo,m,ch,(L==2),(L==3)]).astype(float); b2,se2=logistic(X2,y)
print("with src+letter:",b2.round(3),"+-",(1.96*se2).round(3))
X3=np.column_stack([np.ones(len(y)),lo,m,lo*m]).astype(float); b3,se3=logistic(X3,y)
print("with lo*m:",b3.round(3),"+-",(1.96*se3).round(3))
# within m=0.9 only unique questions per seed: 100/seed
# Paired: same question at m=0.5 and m=0.9 (seed fixed): stuck at 0.9 vs 0.5
for ss in range(3):
    a={qq:yy for qq,yy,mm_,s_ in zip(q,y,m,s) if mm_==0.5 and s_==ss}
    bpair=[(a[qq],yy) for qq,yy,mm_,s_ in zip(q,y,m,s) if mm_==0.9 and s_==ss]
    bp=np.array(bpair); print("seed",ss,"same 100 Qs: stuck at m=0.5",bp[:,0].mean(),"at m=0.9",bp[:,1].mean(),"discordant (0->1,1->0)",((bp[:,0]==0)&(bp[:,1]==1)).sum(),((bp[:,0]==1)&(bp[:,1]==0)).sum())
# start success by source; stuck by source
for src_ in (0,1):
  for mm in (0.5,0.9):
    sel=(ch==src_)&(m==mm); print("challenge" if src_ else "easy", mm, "n",sel.sum(),"start p mean",(1/(1+np.exp(-lo[sel]))).mean().round(3),"stuck",y[sel].mean().round(3))

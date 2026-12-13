import glob,gzip,json,os,numpy as np
R={}
for d in ("~/rlvr-data/ok","~/rlvr-data/n6"):
  for f in glob.glob(os.path.expanduser(d)+"/**/*.json.gz",recursive=True):
    r=json.load(gzip.open(f,"rt")); R.setdefault(r["name"],r)  # keep ok version first
def mi(r,c="1"): return [(l["step"],l["held"][c]["mean"]) for l in r["log"]]
LR={"adam":("1e-06","3e-07"),"sgd":("0.0001","3e-05"),"sgdm":("1e-05","3e-06"),"lion":("1e-06","3e-07")}
print("codes: step majority>=0.99 / step minority<1e-3 / nonzero-grad frac after step 500 / min, end, step of min")
for m in (0.8,0.95):
  for lab,opt,eps in [("Adam","adam",""),("SGD","sgd",""),("SGDm","sgdm",""),("AdamEps","adam","_eps0.001"),("Lion","lion","")]:
    for lr in LR[opt]:
      row=[]
      for s in range(3):
        r=R[f"high_m{m:g}_grpo_{opt}{lr}{eps}_T3000_s{s}"]
        ma=mi(r,"0"); mn=mi(r,"1"); g=np.array(r["per_step"]["grad_norm"])
        t99=next((k for k,v in ma if v>=0.99),None); tab=next((k for k,v in mn if v<1e-3),None)
        kmin,vmin=min(mn,key=lambda x:x[1])
        row.append(f"{t99}/{tab}/{np.mean(g[500:]>0):.3f}/{vmin:.1e}@{kmin}->{mn[-1][1]:.1e}")
      print(m,lab,lr," | ".join(row))
print("verifier m: step maj>=0.99, step Yes<0.5, min Yes@step, end")
for m in (0.9,0.95):
  for lab,nm in [("Adam","ver_m{m}_grpo_adam1e-06_ref_T500_s{s}"),("SGD","ver_m{m}_grpo_sgd0.0001_ref_T500_s{s}"),("SGDm","ver_m{m}_grpo_sgdm1e-05_ref_T500_s{s}"),("AdamEps","ver_m{m}_grpo_adam1e-06_ref_eps0.001_T500_s{s}"),("Lion","ver_m{m}_grpo_lion1e-06_ref_T500_s{s}")]:
    row=[]
    for s in range(3):
      r=R[nm.format(m=f"{m:g}",s=s)]; ma=mi(r,"0"); mn=mi(r,"1")
      t99=next((k for k,v in ma if v>=0.99),None); th=next((k for k,v in mn if v<0.5),None)
      kmin,vmin=min(mn,key=lambda x:x[1])
      row.append(f"{t99}/{th}/{vmin:.1e}@{kmin}->{mn[-1][1]:.2g}")
    print(m,lab," | ".join(row))

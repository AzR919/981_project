import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/ok")+"/**/*.json.gz",recursive=True):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
WS=(0,5,10,15,20,30,40); MS=(0.7,0.8,0.9,0.95,0.99)
def nm(m,w,s): return f"high_m{m:g}_grpo_adam1e-06"+(f"_ws{w}" if w else "")+f"_s{s}"
rows=[]
for m in MS:
  for w in WS:
    for s in range(3):
      r=R[nm(m,w,s)]; L=r["log"]
      k=L[0]["held"]["1"]["mean"]; ktr=L[0]["train"]["1"]["mean"]; end=L[-1]["held"]["1"]["mean"]
      wm=r["warm"]["class_means"] if r["warm"] else None
      rows.append(dict(m=m,w=w,s=s,k=k,ktr=ktr,end=end,ab=end<1e-3,counts=r["counts"],wm=wm,maj0=L[0]["held"]["0"]["mean"],endtr=L[-1]["train"]["1"]["mean"]))
print("counts by m:",{m:[x["counts"] for x in rows if x["m"]==m][0] for m in MS})
for m in MS:
  ab=[x["k"] for x in rows if x["m"]==m and x["ab"]]; pr=[x["k"] for x in rows if x["m"]==m and not x["ab"]]
  print(m,"absorbed knowledge max %.2f (n=%d) | protected knowledge min %.2f (n=%d) | overlap=%s"%(max(ab),len(ab),min(pr) if pr else float('nan'),len(pr), max(ab)>=min(pr) if pr else None))
print("m=0.99 per-run: w s held-k train-k warm-train-means end-held end-train")
for x in rows:
  if x["m"]==0.99 and x["w"]>=15: print(x["w"],x["s"],"%.2f %.2f"%(x["k"],x["ktr"]),x["wm"] and ["%.2f"%v for v in x["wm"]],"%.2g %.2g"%(x["end"],x["endtr"]))
print("m=0.95 per-run w>=20:")
for x in rows:
  if x["m"]==0.95 and x["w"]>=20: print(x["w"],x["s"],"%.2f %.2f"%(x["k"],x["ktr"]),"%.2g"%x["end"])
# N5 bar classification
BARS={0.8:0.65,0.9:0.78,0.95:0.86}
sel=[x for x in rows if x["m"] in BARS and x["w"]>0]
cor=sum((x["k"]>=BARS[x["m"]])==(not x["ab"]) for x in sel); print("N5 bars:",cor,len(sel))
print("protected base rate",sum(not x["ab"] for x in sel))
# best single knowledge threshold per m in-sample, and w-threshold rule
for m in BARS:
  sub=[x for x in sel if x["m"]==m]
  best=max(((sum((x["k"]>=t)==(not x["ab"]) for x in sub),t) for t in np.arange(0.3,1.0,0.01)))
  bw=max(((sum((x["w"]>=t)==(not x["ab"]) for x in sub),t) for t in WS[1:]))
  cbar=sum((x["k"]>=BARS[m])==(not x["ab"]) for x in sub)
  print(m,"N5 bar correct",cbar,"/",len(sub),"| best in-sample k-threshold",best,"| best w-threshold",bw)
  print("   errors:",[(x["w"],x["s"],round(x["k"],2),"abs" if x["ab"] else "prot") for x in sub if (x["k"]>=BARS[m])==x["ab"]])
# single bar common to all m
best=max(((sum((x["k"]>=t)==(not x["ab"]) for x in sel),round(t,2)) for t in np.arange(0.3,1.0,0.01))); print("one common bar in-sample:",best)
# w-only rule common
for t in WS[1:]: print("w>=",t,sum((x["w"]>=t)==(not x["ab"]) for x in sel))
for t in (0.65,0.72,0.78,0.86): print("common bar",t,sum((x["k"]>=t)==(not x["ab"]) for x in sel))
# per-seed monotonic violations
v=[]
for m in MS:
  for s in range(3):
    seq=[[x for x in rows if x["m"]==m and x["w"]==w and x["s"]==s][0]["ab"] for w in WS]
    for i in range(len(WS)):
      for j in range(i+1,len(WS)):
        if (not seq[i]) and seq[j]: v.append((m,s,WS[i],WS[j]))
print("per-seed: protected at smaller w but absorbed at larger w:",v)

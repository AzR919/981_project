import glob,gzip,json,os,sys
def load(d):
    R={}
    for f in glob.glob(os.path.expanduser(d)+"/**/*.json.gz",recursive=True):
        r=json.load(gzip.open(f,"rt")); r["_file"]=f; R.setdefault(r["name"],[]).append(r)
    return R
ok=load("~/rlvr-data/ok"); n6=load("~/rlvr-data/n6")
for m in ("0.95","0.99"):
  for s in range(3):
    n=f"ver_m{m}_grpo_adam1e-06_ref_T500_s{s}"
    a=ok[n][0]; b=n6[n][0]
    ca,cb=a["config"],b["config"]
    diff={k:(ca.get(k),cb.get(k)) for k in set(ca)|set(cb) if ca.get(k)!=cb.get(k) and k not in("out",)}
    ma=[l["held"]["1"]["mean"] for l in a["log"]]; mb=[l["held"]["1"]["mean"] for l in b["log"]]
    print(n, "cfgdiff",diff)
    print("  ok steps",[l["step"] for l in a["log"]][:8], "n6 steps",[l["step"] for l in b["log"]][:8])
    print("  ok min/end %.2g %.2g ; n6 min/end %.2g %.2g"%(min(ma),ma[-1],min(mb),mb[-1]))
# N6 m0.9 adam vs ok verifier configs
n="ver_m0.9_grpo_adam1e-06_ref_T500_s0"; b=n6[n][0]["config"]
o="ver_m0.9_grpo_sgd0.0001_ref_T500_s0"; a=ok[o][0]["config"]
print("N6 m0.9 adam vs O sgd cfg diff:",{k:(a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)})
for s in range(3):
  r=n6[f"ver_m0.9_grpo_adam1e-06_ref_T500_s{s}"][0]
  print("N6 0.9 adam s",s,"steps",[l["step"] for l in r["log"]][:6], "len",len(r["log"]))

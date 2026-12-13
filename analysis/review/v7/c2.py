import glob,gzip,json,os,numpy as np
R={}
for f in glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/*.json.gz"):
    r=json.load(gzip.open(f,"rt")); R[r["name"]]=r
C="high_m0.95_grpo_adam1e-06"
print("== switch records (codes R)")
for n in sorted(R):
    if n.startswith(C) and "T1500" in n:
        r=R[n]; c=r["config"]
        print(n.replace(C,""), "switch",r["switch"], "| cfg switch_at",c["switch_at"],"G",c["G"],"bal",c["balance"],"cw",c["class_weight"],"kl",c["kl_beta"],c["kl_dir"],c["kl_ref"],"adv",c["adv"],c["passk"],"dose",c["sft_dose"],"guided",c["guided"], "cls_w",r["class_weights"])

import glob,gzip,json,os
for f in sorted(glob.glob(os.path.expanduser("~/rlvr-data/rd")+"/*/ver_m0.95*T60*.json.gz")):
    r=json.load(gzip.open(f,"rt")); s=[l["held"]["1"]["mean"] for l in r["log"]]
    print(r["name"], "min %.1e end %.1e"%(min(s),s[-1]), "secs", r["log"][-1].get("seconds"))

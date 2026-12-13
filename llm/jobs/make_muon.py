"""Write llm/jobs/muon.txt: the Muon suite (analysis/review/PREREG_MUON.md). One line per host, balanced by estimated
minutes. usage: python llm/jobs/make_muon.py [hosts]"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 else 8
CODES = "python llm/codes.py train --overlap high --rule grpo --opt muon --out $OUT"
VER = ("python llm/codes.py train --task verifier --verifier-ref --pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json "
       "--rule grpo --opt muon --train-micro 4 --out $OUT")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
jobs = []
for s in range(3):
    for lr in ("1e-5", "3e-6"):
        for m in (0.8, 0.95):
            jobs.append((7, f"{CODES} --lr {lr} --m {m} --steps 3000 --eval-every 50 --dense 1:30 --seed {s}"))
        for m in (0.9, 0.95):
            jobs.append((18, f"{VER} --lr {lr} --m {m} --steps 500 --eval-every 25 --dense 1:15 --seed {s}"))
jobs.sort(key=lambda j: -j[0])
shards, load = [[] for _ in range(H)], [0] * H
for t, c in jobs:
    i = load.index(min(load))
    shards[i].append(c)
    load[i] += t
open("llm/jobs/muon.txt", "w").write("\n".join(MEM + "; " + "; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs; estimated minutes per host:", [round(x) for x in load])

"""Write llm/jobs/ok.txt: suites O (optimisers) and K (knowledge), pre-registered in analysis/review/PREREG_OK.md.
One line per host; jobs balanced by estimated minutes (longest first). Launched with AFTER=rd so each host starts
once its batch-1 job list has finished.
usage: python llm/jobs/make_ok.py <hosts>"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 else 8
CODES = "python llm/codes.py train --overlap high --rule grpo --out $OUT"
VER = ("python llm/codes.py train --task verifier --verifier-ref --pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json "
       "--rule grpo --train-micro 4 --out $OUT")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
OPTS = {"adam": ("1e-6", "3e-7"), "sgd": ("1e-4", "3e-5"), "sgdm": ("1e-5", "3e-6"),
        "adam --adam-eps 1e-3": ("1e-6", "3e-7"), "lion": ("1e-6", "3e-7")}
VER_LR = {"sgd": "1e-4", "sgdm": "1e-5", "adam --adam-eps 1e-3": "1e-6", "lion": "1e-6"}
jobs = []
for s in range(3):
    # O, codes
    for opt, lrs in OPTS.items():
        for lr in lrs:
            for m in (0.8, 0.95):
                jobs.append((9, f"{CODES} --opt {opt} --lr {lr} --m {m} --steps 3000 --eval-every 50 --dense 1:30 --seed {s}"))
    # O, verifier
    for opt, lr in VER_LR.items():
        for m in (0.9, 0.95):
            jobs.append((14, f"{VER} --opt {opt} --lr {lr} --m {m} --steps 500 --eval-every 25 --dense 1:15 --seed {s}"))
    # K, codes
    for w in (0, 5, 10, 15, 20, 30, 40):
        for m in (0.7, 0.8, 0.9, 0.95, 0.99):
            jobs.append((3.5, f"{CODES} --opt adam --lr 1e-6 --m {m}" + (f" --warm-steps {w}" if w else "")
                         + f" --steps 1000 --seed {s}"))
    # K, verifier
    for w in (0, 5, 10, 20):
        for m in (0.95, 0.99):
            jobs.append((15, f"{VER} --opt adam --lr 1e-6 --m {m}" + (f" --warm-steps {w}" if w else "")
                         + f" --steps 500 --eval-every 25 --dense 1:15 --seed {s}"))
jobs.sort(key=lambda j: -j[0])
shards, load = [[] for _ in range(H)], [0] * H
for t, c in jobs:
    i = load.index(min(load))
    shards[i].append(c)
    load[i] += t
with open("llm/jobs/ok.txt", "w") as f:
    f.write("\n".join(MEM + "; " + "; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs; estimated minutes per host:", [round(x) for x in load])

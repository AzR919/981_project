"""Write llm/jobs/prev.txt: suite P, prevention from step 0 with the gradient-at-zero levers, pre-registered in
analysis/review/PREREG_PREV.md. Lines of about TARGET minutes, longest first, for llm/queue.sh.
usage: python llm/jobs/make_prev.py"""
POOL = "--pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json"
CODES = "python llm/codes.py train --overlap high --opt adam --lr 1e-6 --out $OUT"
VER = f"python llm/codes.py train --task verifier --verifier-ref {POOL} --opt adam --lr 1e-6 --train-micro 4 --out $OUT"
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
TARGET = 60
jobs = []   # (minutes, command)

# P1. Codes, m = 0.95, 1,000 steps, 5 seeds (KL to the start already prevents here: N2, R/D).
for arm in ("--guided", "--sft-dose 0.1"):
    for s in range(5):
        jobs.append((4, f"{CODES} --rule grpo --m 0.95 {arm} --seed {s}"))
# P2. Grader with the reference, m = 0.95 and 0.99, 600 steps, 3 seeds.
for m in (0.95, 0.99):
    for arm in ("--guided", "--sft-dose 0.1", "--kl-beta 0.1 --kl-dir forward"):
        for s in range(3):
            jobs.append((21, f"{VER} --rule grpo --m {m} --steps 600 --eval-every 25 {arm} --seed {s}"))

jobs.sort(key=lambda j: -j[0])
lines, cur, t = [], [], 0
for mins, c in jobs:
    if cur and t + mins > TARGET:
        lines.append(cur)
        cur, t = [], 0
    cur.append(c)
    t += mins
lines.append(cur)
open("llm/jobs/prev.txt", "w").write("\n".join(MEM + "; " + "; ".join(l) for l in lines) + "\nSTOP\n")
print(len(jobs), "runs in", len(lines), "lines; about", round(sum(m for m, _ in jobs) / 60), "GPU-hours")

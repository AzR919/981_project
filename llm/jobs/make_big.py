"""Write llm/jobs/big.txt: suite B, the grader at Qwen2.5-1.5B-Instruct, pre-registered in analysis/review/PREREG_BIG.md.
Full fine-tuning of 1.5B with AdamW does not fit a 24 GB GPU, so every run uses AdamW with 8-bit moment states
(--opt adam8bit); B3 checks at 0.5B that this optimiser change alone does not change the outcome.
One run per line (a 1.5B run is about an hour), longest first.
usage: python llm/jobs/make_big.py"""
POOL = "--pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json"
VER = f"python llm/codes.py train --task verifier --verifier-ref {POOL} --opt adam8bit --lr 1e-6 --out $OUT"
BIG = "--model Qwen/Qwen2.5-1.5B-Instruct --train-micro 1 --eval-chunk 32"
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
S = range(3)
jobs = []   # (minutes, command)

# B1. GRPO on the grader at 1.5B: the skew cliff (0.5B: kept at 90%, always "No" at 95% and 99%).
for m in (0.9, 0.95, 0.99):
    for s in S:
        jobs.append((65, f"{VER} {BIG} --rule grpo --m {m} --steps 600 --eval-every 25 --seed {s}"))
# B2. Supervised training on the same labels at 95%, and the guided revival at 99% (switch at step 100).
for s in S:
    jobs.append((65, f"{VER} {BIG} --rule sft --m 0.95 --steps 600 --eval-every 25 --seed {s}"))
    jobs.append((65, f"{VER} {BIG} --rule grpo --m 0.99 --steps 600 --eval-every 25 --dense 95:130 "
                     f"--switch-at 100 --switch='--guided' --seed {s}"))
# B3. The optimiser control at 0.5B: 8-bit AdamW against the existing full-precision AdamW runs.
for m in (0.9, 0.95):
    for s in S:
        jobs.append((21, f"{VER} --train-micro 4 --rule grpo --m {m} --steps 600 --eval-every 25 --seed {s}"))

jobs.sort(key=lambda j: -j[0])
lines, cur, t = [], [], 0
for mins, c in jobs:
    if cur and t + mins > 65:
        lines.append(cur)
        cur, t = [], 0
    cur.append(c)
    t += mins
lines.append(cur)
# Line 0: a 30-step 1.5B run (memory and speed check; not scored), so a setting that does not fit is caught
# before the hour-long lines start (the queue reads each line only when it places it).
lines.insert(0, [f"{VER} {BIG} --rule grpo --m 0.95 --steps 30 --eval-every 10 --seed 99"])
open("llm/jobs/big.txt", "w").write("\n".join(MEM + "; " + "; ".join(l) for l in lines) + "\nSTOP\n")
print(len(jobs), "runs in", len(lines), "lines; about", round(sum(m for m, _ in jobs) / 60), "GPU-hours")

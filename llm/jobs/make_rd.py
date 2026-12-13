"""Write llm/jobs/rd.txt: suites R (revival after a collapse) and D (prevent or delay), pre-registered in
analysis/review/PREREG_RD.md. One line per host; jobs balanced by estimated minutes (longest first).
usage: python llm/jobs/make_rd.py <hosts>"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 else 8
CODES = "python llm/codes.py train --overlap high --rule grpo --opt adam --lr 1e-6 --out $OUT"
VER = ("python llm/codes.py train --task verifier --verifier-ref --pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json "
       "--rule grpo --opt adam --lr 1e-6 --train-micro 4 --out $OUT")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
jobs = []   # (minutes, command)

# R. Revival: plain GRPO until the minority has collapsed, then switch the training rule.
R_CODES = ["", "--balance", "--G 64", "--class-weight 1", "--kl-beta 1 --kl-dir forward --kl-ref switch",
           "--kl-beta 0.1 --kl-dir forward", "--kl-beta 1 --kl-dir forward", "--adv rloo_k --passk 4",
           "--sft-dose 0.1", "--sft-dose 1", "--guided"]
R_VER = ["", "--balance", "--class-weight 1", "--kl-beta 1 --kl-dir forward --kl-ref switch",
         "--kl-beta 1 --kl-dir forward", "--adv rloo_k --passk 4", "--sft-dose 0.1", "--guided"]
for s in range(3):
    for sw in R_CODES:
        arm = f" --switch-at 300 --switch='{sw}'" if sw else ""
        jobs.append((5, f"{CODES} --m 0.95 --steps 1500 --eval-every 25 --dense 295:340{arm} --seed {s}"))
    for sw in R_VER:
        arm = f" --switch-at 100 --switch='{sw}'" if sw else ""
        jobs.append((17, f"{VER} --m 0.99 --steps 600 --eval-every 25 --dense 95:130{arm} --seed {s}"))

# D. Prevent or delay: the protecting arms run 10x longer.
D_CODES = ["--kl-beta 0.03 --kl-dir forward", "--kl-beta 0.1 --kl-dir forward", "--adv rloo_k --passk 4",
           "--warm-p0 0.9", "--kl-beta 1 --kl-dir reverse --kl-off-after 250",
           "--kl-beta 1 --kl-dir reverse --reset-every 250", "--class-weight 1"]
for s in range(3):
    for arm in D_CODES:
        jobs.append((30, f"{CODES} --m 0.95 --steps 10000 --eval-every 100 {arm} --seed {s}"))
    jobs.append((80, f"{VER} --m 0.9 --steps 3000 --eval-every 100 --seed {s}"))
    jobs.append((80, f"{VER} --m 0.99 --steps 3000 --eval-every 100 --class-weight 1 --seed {s}"))

# Pilot for suite O (registered separately): verifier learning rates per optimiser, 60 steps.
for opt, lrs in (("sgd", ("1e-4", "1e-3")), ("sgdm", ("1e-5", "1e-4")), ("lion", ("3e-7", "1e-6")),
                 ("adam --adam-eps 1e-3", ("1e-6", "1e-5"))):
    for lr in lrs:
        jobs.append((3, VER.replace("--opt adam --lr 1e-6", f"--opt {opt} --lr {lr}")
                     + " --m 0.95 --steps 60 --eval-every 10 --seed 0"))

jobs.sort(key=lambda j: -j[0])
shards, load = [[] for _ in range(H)], [0] * H
for t, c in jobs:
    i = load.index(min(load))
    shards[i].append(c)
    load[i] += t
shards = [sorted(sh, key=lambda c: "--steps 60 " not in c) for sh in shards]   # pilots first on each host
with open("llm/jobs/rd.txt", "w") as f:
    f.write("\n".join(MEM + "; " + "; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs; estimated minutes per host:", load)

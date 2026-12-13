"""Write llm/jobs/g.txt: G1 (multiple choice: prevention, revival, baselines) and G4 (late collapse, seeds 3-8),
pre-registered in analysis/review/PREREG_G.md. One line per host, balanced by estimated minutes (longest first).
usage: python llm/jobs/make_g.py [hosts]"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MCQ = "python llm/codes.py train --task mcq --K 4 --train-micro 16 --opt adam --lr 1e-6 --out $OUT"
GRPO = "--rule grpo --dense 1:5"
CODES = "python llm/codes.py train --overlap high --rule grpo --opt adam --lr 1e-6 --out $OUT"
VER = ("python llm/codes.py train --task verifier --verifier-ref --pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json "
       "--rule grpo --opt adam --lr 1e-6 --train-micro 4 --out $OUT")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
PREVENT = ["--sft-dose 0.1", "--guided", "--kl-beta 0.1 --kl-dir forward", "--kl-beta 1 --kl-dir forward",
           "--class-weight 1", "--adv rloo_k --passk 4"]
PREVENT_07 = ["--sft-dose 0.1", "--guided", "--class-weight 1"]
REVIVE = ["", "--guided", "--sft-dose 0.1", "--kl-beta 0.1 --kl-dir forward"]
jobs = []
for s in range(3):
    # G1 baselines at the current commit (N4 reproduced, now logging all four letters on the test set)
    jobs.append((8, f"{MCQ} {GRPO} --m 0.9 --seed {s}"))
    jobs.append((9, f"{MCQ} --rule sft --m 0.9 --seed {s}"))
    jobs.append((8, f"{MCQ} {GRPO} --kl-beta 0.03 --kl-dir forward --m 0.9 --seed {s}"))
    for arm in PREVENT:
        jobs.append((8, f"{MCQ} {GRPO} {arm} --m 0.9 --seed {s}"))
    for arm in PREVENT_07:
        jobs.append((8, f"{MCQ} {GRPO} {arm} --m 0.7 --seed {s}"))
    for sw in REVIVE:
        jobs.append((12, f"{MCQ} --rule grpo --dense 295:340 --eval-every 25 --steps 1500 --m 0.9"
                         + (f" --switch-at 300 --switch='{sw}'" if sw else "") + f" --seed {s}"))
for s in range(3, 9):
    # G4 late collapse
    jobs.append((21, f"{CODES} --m 0.95 --steps 10000 --eval-every 100 --kl-beta 1 --kl-dir reverse --kl-off-after 250 --seed {s}"))
    jobs.append((66, f"{VER} --m 0.9 --steps 3000 --eval-every 100 --seed {s}"))
jobs.sort(key=lambda j: -j[0])
shards, load = [[] for _ in range(H)], [0] * H
for t, c in jobs:
    i = load.index(min(load))
    shards[i].append(c)
    load[i] += t
open("llm/jobs/g.txt", "w").write("\n".join(MEM + "; " + "; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs; estimated minutes per host:", [round(x) for x in load])

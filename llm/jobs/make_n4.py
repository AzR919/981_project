"""Write llm/jobs/n4.txt: N4, real multiple-choice questions (ARC, four options) with the correct letter skewed
toward A (analysis/review/PREREG_N4.md). Jobs are spread over H hosts by estimated cost.

usage: python llm/jobs/make_n4.py [H] [--no-big]      (default 8 hosts; --no-big drops the 1.5B arm)
"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8
BIG = "--no-big" not in sys.argv
T = "python llm/codes.py train --task mcq --K 4 --train-micro 16 --out $OUT"
GRPO = "--rule grpo --opt adam --lr 1e-6 --dense 1:5"
SFT = "--rule sft --opt adam --lr 1e-6"
Q15 = "--model Qwen/Qwen2.5-1.5B-Instruct"
jobs = []          # (relative cost, command)


def add(cost, cmd):
    jobs.append((cost, " ".join(cmd.split())))


S = range(3)
for s in S:
    # A. GRPO dose: m = share of training questions whose answer is A (0.25 = balanced; 1.0 = A only).
    for m in (0.25, 0.5, 0.7, 0.9, 1.0):
        add(1, f"{T} {GRPO} --m {m} --seed {s}")
    # B. Supervised training on the same data.
    for m in (0.25, 0.5, 0.7, 0.9):
        add(1, f"{T} {SFT} --m {m} --seed {s}")
    # C. GRPO with forward KL to the base model (beta 0.03, the N2 setting that protected).
    for m in (0.5, 0.7, 0.9):
        add(1, f"{T} {GRPO} --kl-beta 0.03 --kl-dir forward --m {m} --seed {s}")
    # D. First-step push between the letters at the base model.
    add(0.3, f"python llm/codes.py push --task mcq --K 4 --micro 8 --seed {s} --out $OUT")
    # E. A larger model (descriptive).
    if BIG:
        for m in (0.25, 0.7, 0.9):
            add(3, f"{T} {GRPO} {Q15} --m {m} --seed {s}")
        add(3, f"{T} {SFT} {Q15} --m 0.9 --seed {s}")

shards, load = [[] for _ in range(H)], [0] * H
for cost, cmd in sorted(jobs, key=lambda j: -j[0]):
    i = load.index(min(load))
    shards[i].append(cmd)
    load[i] += cost
with open("llm/jobs/n4.txt", "w") as f:
    f.write("\n".join("; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs;", [len(sh) for sh in shards], "per host; relative cost per host", load)

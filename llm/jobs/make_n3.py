"""Write llm/jobs/n3.txt: N3, the checks that adversarial review v6 asked for on N1/N2
(analysis/review/PREREG_N3.md). Jobs are spread over H hosts by estimated cost.

usage: python llm/jobs/make_n3.py [H]      (default 6)
"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 else 6
T = "python llm/codes.py train --overlap high --out $OUT"
GRPO = "--rule grpo --opt adam --lr 1e-6"
DENSE = "--dense 1:100"
jobs = []          # (minutes, command)


def add(cost, cmd):
    jobs.append((cost, " ".join(cmd.split())))


S = range(3)
# A. The fall, one evaluation per step for the first 100 steps.
for s in S:
    for m in (0.5, 0.8, 0.95):
        add(3, f"{T} {GRPO} {DENSE} --m {m} --seed {s}")
    add(3, f"{T} --rule exact --opt sgd --lr 1e-4 {DENSE} --m 0.8 --seed {s}")
    add(3, f"{T} --rule sft --opt adam --lr 1e-6 {DENSE} --m 0.95 --seed {s}")
# B. Step size: 10x and about 30-100x lower, with proportionally more steps.
for s in S:
    for m in (0.5, 0.8):
        add(7, f"{T} --rule grpo --opt adam --lr 1e-7 --steps 3000 --m {m} --seed {s}")
        add(7, f"{T} --rule exact --opt sgd --lr 1e-5 --steps 3000 --m {m} --seed {s}")
    add(21, f"{T} --rule grpo --opt adam --lr 3e-8 --steps 10000 --eval-every 100 --m 0.8 --seed {s}")
    add(21, f"{T} --rule exact --opt sgd --lr 1e-6 --steps 10000 --eval-every 100 --m 0.8 --seed {s}")
# C. Labels: swapped assignment, header order, label sets screened for a balanced base prior.
for s in S:
    add(3, f"{T} {GRPO} {DENSE} --swap-labels --m 0.8 --seed {s}")
    for flags in ("", "--swap-labels", "--header-rev", "--swap-labels --header-rev"):
        add(3, f"{T} {GRPO} {DENSE} {flags} --m 0.65 --seed {s}")
    for m in (0.55, 0.6, 0.65, 0.7, 0.8):
        add(3, f"{T} {GRPO} {DENSE} --min-prior 0.4 --m {m} --seed {s}")
# D. Advantage rules that give all-wrong groups a gradient.
for s in S:
    for adv in ("nsr", "virtual", "pm_alpha"):
        for m in (0.8, 0.95):
            add(3, f"{T} {GRPO} {DENSE} --adv {adv} --m {m} --seed {s}")
# E. Reverse KL (beta 1) for the first 50 or 250 steps, then no KL: the control for the reset arms.
for s in S:
    for off in (50, 250):
        for m in (0.8, 0.95):
            add(3, f"{T} {GRPO} --kl-beta 1 --kl-dir reverse --kl-off-after {off} --m {m} --seed {s}")
# F. The late fall of the 0.99 warm start (N2, m = 0.95, seed 1), and whether such falls recur over 3,000 steps.
add(3, f"{T} {GRPO} --warm-p0 0.99 --dense 650:850 --m 0.95 --seed 1")
add(3, f"{T} {GRPO} --warm-p0 0.99 --dense 650:850 --adam-eps 1e-6 --m 0.95 --seed 1")
for s in S:
    for p0 in (0.9, 0.99):
        add(8, f"{T} {GRPO} --warm-p0 {p0} --steps 3000 --m 0.95 --seed {s}")
# G. K = 3 with label sets screened so that every class starts at 0.2 or more.
for s in S:
    for m in ("0.3333333333", 0.5, 0.7, 0.9):
        add(3, f"{T} {GRPO} {DENSE} --K 3 --min-prior 0.2 --m {m} --seed {s}")
    add(3, f"{T} --rule sft --opt adam --lr 1e-6 --K 3 --min-prior 0.2 --m 0.9 --seed {s}")
    add(3, f"python llm/codes.py push --K 3 --min-prior 0.2 --overlap high --seed {s} --out $OUT")

shards, load = [[] for _ in range(H)], [0] * H
for cost, cmd in sorted(jobs, key=lambda j: -j[0]):
    i = load.index(min(load))
    shards[i].append(cmd)
    load[i] += cost
with open("llm/jobs/n3.txt", "w") as f:
    f.write("\n".join("; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs;", [len(sh) for sh in shards], "per host; estimated minutes per host", load)

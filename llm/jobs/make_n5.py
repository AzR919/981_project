"""Write llm/jobs/n5.txt: N5, does the interaction measured after a warm start predict absorption?
(analysis/review/PREREG_N5.md). Invented codes, two labels, GRPO Adam 1e-6 as in N1/N2; warm start to p0 (class-
balanced supervised), then the first-order push at steps 0, 25 and 100 of RL, then 1,000 GRPO steps.
usage: python llm/jobs/make_n5.py <hosts>"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 else 7
T = ("python llm/codes.py train --overlap high --steps 1000 --rule grpo --opt adam --lr 1e-6 "
     "--push-at 0,25,100 --out $OUT")
cmds = []
for p0 in (0, 0.6, 0.7, 0.8, 0.9):
    for m in (0.8, 0.9, 0.95):
        for s in range(3):
            cmds.append(f"{T}{f' --warm-p0 {p0}' if p0 else ''} --m {m} --seed {s}")
shards = [[] for _ in range(H)]
for i, c in enumerate(cmds):
    shards[i % H].append(c)
with open("llm/jobs/n5.txt", "w") as f:
    f.write("\n".join("; ".join(sh) for sh in shards) + "\n")
print(len(cmds), [len(sh) for sh in shards])

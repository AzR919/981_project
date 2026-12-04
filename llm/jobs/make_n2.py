"""Write llm/jobs/n2.txt: N2, the toy's main levers, dose curve and K = 3 in the nonsense-code setting
(analysis/review/PREREG_N2.md), split round-robin over 8 GPU hosts (lab cap)."""

BASE = "python llm/codes.py train --overlap high --steps 1000 --out $OUT"
ADAM = "--rule grpo --opt adam --lr 1e-6"
cmds = []
arms = [""]                                                                       # plain GRPO, same commit
arms += [f"--kl-beta {b} --kl-dir forward" for b in (0.03, 0.1, 0.3, 1)]
arms += [f"--kl-beta {b} --kl-dir reverse" for b in (0.03, 0.1, 0.3, 1)]
arms += [f"--kl-beta 1 --kl-dir reverse --reset-every {n}" for n in (10, 50, 250)]
arms += ["--kl-beta 1 --kl-dir forward --reset-every 50"]
arms += [f"--adv rloo_k --passk {k}" for k in (2, 4, 8)]
arms += [f"--warm-p0 {p}" for p in (0.7, 0.9, 0.99)]
for arm in arms:
    for m in (0.8, 0.95):
        for s in range(3):
            cmds.append(f"{BASE} {ADAM} {arm} --m {m} --seed {s}")
for m in (0.55, 0.6, 0.65, 0.7, 0.75):
    for s in range(3):
        cmds.append(f"{BASE} {ADAM} --m {m} --seed {s}")
        cmds.append(f"{BASE} --rule exact --opt sgd --lr 1e-4 --m {m} --seed {s}")
for m in ("0.3333333333", 0.5, 0.7, 0.9):
    for s in range(3):
        cmds.append(f"{BASE} {ADAM} --K 3 --m {m} --seed {s}")
for s in range(3):
    cmds.append(f"{BASE} --rule sft --opt adam --lr 1e-6 --K 3 --m 0.9 --seed {s}")
    cmds.append(f"python llm/codes.py push --K 3 --overlap high --seed {s} --out $OUT")
H = 8
shards = [[] for _ in range(H)]
for i, c in enumerate(cmds):
    shards[i % H].append(c)
with open("llm/jobs/n2.txt", "w") as f:
    f.write("\n".join("; ".join(sh) for sh in shards) + "\n")
print(len(cmds), [len(sh) for sh in shards])

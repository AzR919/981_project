"""Write llm/jobs/n1.txt: the N1 grid (nonsense codes) split round-robin over 8 GPU hosts (lab cap)."""

cmds = []
for ov in ["high", "mid", "low"]:
    for s in range(3):
        cmds.append(f"python llm/codes.py push --overlap {ov} --seed {s} --out $OUT")
for ov in ["high", "mid", "low"]:
    for m in [0.5, 0.8, 0.95]:
        for s in range(3):
            for rule, opt, lr in [("grpo", "adam", "1e-6"), ("sft", "adam", "1e-6"), ("grpo", "sgd", "1e-4"),
                                  ("sft", "sgd", "1e-4"), ("exact", "sgd", "1e-4")]:
                cmds.append(f"python llm/codes.py train --overlap {ov} --m {m} --rule {rule} --opt {opt} "
                            f"--lr {lr} --steps 1000 --seed {s} --out $OUT")
H = 8
shards = [[] for _ in range(H)]
for i, c in enumerate(cmds):
    shards[i % H].append(c)
with open("llm/jobs/n1.txt", "w") as f:
    f.write("\n".join("; ".join(sh) for sh in shards) + "\n")
print(len(cmds), [len(sh) for sh in shards])

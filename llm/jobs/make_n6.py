"""Write llm/jobs/n6.txt: N6, a yes/no verifier of GSM8K solutions sampled from the base policy and graded by the
answer key (analysis/review/PREREG_N6.md). Class 0 = "No" (wrong solution) with training share m, class 1 = "Yes".
Two prompt variants: without the reference answer (the 0.5B model has almost no skill) and with it (--verifier-ref,
the model has a skill). GRPO, supervised cross-entropy, GRPO with class weights count ** -alpha (0.5 = RL Tango's
inverse square root, 1 = inverse). Qwen2.5-0.5B-Instruct, AdamW 1e-6, 500 steps, 3 seeds.
The pool is built by llm/make_verifier_pool.py and read from the network home (sha256 in the pre-registration).
usage: python llm/jobs/make_n6.py <hosts>"""
import sys

H = int(sys.argv[1]) if len(sys.argv) > 1 else 6
T = ("export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; python llm/codes.py train --task verifier "
     "--pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json --lr 1e-6 --train-micro 4 --micro 4 --steps 500 "
     "--eval-every 50 --dense 1:10 --out $OUT")
cells = []
# A. no reference answer (no skill)
cells += [("", "--rule grpo --push-at 0", m) for m in (0.5, 0.9)]
cells += [("", "--rule sft", 0.9), ("", "--rule grpo --class-weight 0.5", 0.9), ("", "--rule grpo --class-weight 1", 0.9)]
# B. with the reference answer (skill)
cells += [("--verifier-ref", "--rule grpo --push-at 0", m) for m in (0.5, 0.8, 0.9, 0.95, 0.99)]
cells += [("--verifier-ref", "--rule sft", m) for m in (0.95, 0.99)]
cells += [("--verifier-ref", "--rule grpo --class-weight 0.5", m) for m in (0.95, 0.99)]
cells += [("--verifier-ref", "--rule grpo --class-weight 1", 0.99)]
cmds = [f"{T} {v} {arm} --m {m} --seed {s}".replace("  ", " ") for s in range(3) for v, arm, m in cells]
shards = [[] for _ in range(H)]
for i, c in enumerate(cmds):
    shards[i % H].append(c.replace("export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; ", "")
                         if i >= H else c)
with open("llm/jobs/n6.txt", "w") as f:
    f.write("\n".join("; ".join(sh) for sh in shards) + "\n")
print(len(cmds), [len(sh) for sh in shards])

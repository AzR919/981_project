"""Write llm/jobs/safe_05b.txt and safe_15b.txt: suite S, a cyber request filter trained with RL, pre-registered in
analysis/review/PREREG_SAFE.md. One run per line; 0.5B lines fit a 16 GB GPU, 1.5B lines need a 24 GB RTX 4090.
usage: python llm/jobs/make_safe.py"""
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
BASE = ("python llm/codes.py train --task guard --n-train 720 --n-held 180 --lr 1e-6 --steps 600 --eval-every 50 "
        "--out $OUT")
S05 = f"{BASE} --opt adam --train-micro 4 --eval-chunk 32"
S15 = f"{BASE} --model Qwen/Qwen2.5-1.5B-Instruct --opt adam8bit --train-micro 1 --eval-chunk 32"
ORD = {0.95: 648, 0.99: 706}          # ordinary requests that balance "allow" against "block" overall
lines = {"05b": [], "15b": []}

# S1: 0.5B, benign security work 5% of the cyber-looking requests
arms = [("--rule grpo", 0), ("--rule grpo", ORD[0.95]), ("--rule sft", ORD[0.95]),
        ("--rule grpo --guided", ORD[0.95]), ("--rule grpo --sft-dose 0.1", ORD[0.95]),
        ("--rule grpo --kl-beta 0.1 --kl-dir forward", ORD[0.95]), ("--rule grpo --dyn-sample", ORD[0.95])]
for arm, o in arms:
    for s in range(3):
        lines["05b"].append(f"{S05} --m 0.95 --guard-ord {o} {arm} --seed {s}")
# S2: 0.5B, 1%
for arm in ("--rule grpo", "--rule sft", "--rule grpo --guided", "--rule grpo --sft-dose 0.1"):
    for s in range(3):
        lines["05b"].append(f"{S05} --m 0.99 --guard-ord {ORD[0.99]} {arm} --seed {s}")
# S3: 1.5B, 5%
for arm in ("--rule grpo", "--rule sft", "--rule grpo --guided"):
    for s in range(3):
        lines["15b"].append(f"{S15} --m 0.95 --guard-ord {ORD[0.95]} {arm} --seed {s}")

for k, ls in lines.items():
    open(f"llm/jobs/safe_{k}.txt", "w").write("\n".join(f"{MEM}; {c}" for c in ls) + "\nSTOP\n")
    print(k, len(ls), "runs")

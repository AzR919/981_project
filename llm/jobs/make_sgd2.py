"""Write llm/jobs/sgd2.txt: SGD on the 95% and 99% grader (analysis/review/PREREG_SGD2.md). 12 runs, 6 hosts."""
VER = ("python llm/codes.py train --task verifier --verifier-ref --pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json "
       "--rule grpo --opt sgd --train-micro 4 --steps 500 --eval-every 25 --dense 1:30 --out $OUT")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
jobs = [f"{VER} --m {m} --lr {lr} --seed {s}" for m in (0.95, 0.99) for lr in ("1e-5", "3e-6") for s in range(3)]
shards = [jobs[i::6] for i in range(6)]
open("llm/jobs/sgd2.txt", "w").write("\n".join(MEM + "; " + "; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs on", len(shards), "hosts")

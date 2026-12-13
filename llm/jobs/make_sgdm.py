"""Write llm/jobs/sgdm.txt: speed-matched SGD on the 90% grader (analysis/review/PREREG_SGD.md). 9 runs, 8 hosts."""
VER = ("python llm/codes.py train --task verifier --verifier-ref --pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json "
       "--rule grpo --opt sgd --train-micro 4 --m 0.9 --steps 500 --eval-every 25 --dense 1:30 --out $OUT")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
jobs = [f"{VER} --lr {lr} --seed {s}" for lr in ("3e-5", "1e-5", "3e-6") for s in range(3)]
shards = [[j] for j in jobs[:8]]
shards[0].append(jobs[8])
open("llm/jobs/sgdm.txt", "w").write("\n".join(MEM + "; " + "; ".join(sh) for sh in shards) + "\n")
print(len(jobs), "jobs on", len(shards), "hosts")

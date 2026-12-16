"""Write llm/jobs/q.txt: suite Q, reverse KL (the direction GRPO uses) and gradient clipping on the grader,
pre-registered in analysis/review/PREREG_Q.md. One run per line, for llm/queue.sh. The settings copy suites P, R/D
and M exactly, so their runs are the controls.
usage: python llm/jobs/make_q.py"""
POOL = "--pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json"
VER = (f"python llm/codes.py train --task verifier --verifier-ref {POOL} --opt adam --lr 1e-6 --train-micro 4 --eval-chunk 32 "
       "--out $OUT --rule grpo --steps 600 --eval-every 25")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
jobs = []
for s in range(3):
    # Q2: GRPO for 100 steps, then reverse KL 1 to the start (control: R/D's switch to forward KL 1)
    jobs.append(f"{VER} --m 0.99 --dense 95:130 --switch-at 100 --switch='--kl-beta 1 --kl-dir reverse' --seed {s}")
    # Q1: reverse KL 0.1 from step 0 (control: suite P's forward KL 0.1)
    for m in (0.95, 0.99):
        jobs.append(f"{VER} --m {m} --kl-beta 0.1 --kl-dir reverse --seed {s}")
    # Q3: plain GRPO with the global gradient norm clipped to 1.0 (control: suite L's GRPO)
    for m in (0.95, 0.99):
        jobs.append(f"{VER} --m {m} --max-grad-norm 1 --seed {s}")
open("llm/jobs/q.txt", "w").write("\n".join(MEM + "; " + j for j in jobs) + "\nSTOP\n")
print(len(jobs), "runs, one per line")

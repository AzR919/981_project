"""Write llm/jobs/w.txt: suite W, pre-registered in analysis/review/PREREG_W.md. One line per queue slot, for
llm/queue.sh. W1: the 95% grader with clipping in a window of steps (suite Q's settings). W2: codes with a
supervised warm start at new skews and with class-weighted warm starts (suite O's settings); codes runs are short,
so one line holds six of them.
usage: python llm/jobs/make_w.py"""
POOL = "--pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json"
VER = (f"python llm/codes.py train --task verifier --verifier-ref {POOL} --opt adam --lr 1e-6 --train-micro 4 --eval-chunk 32 "
       "--out $OUT --rule grpo --steps 600 --eval-every 25 --m 0.95 --max-grad-norm 1 --dense 1:16")
CODES = "python llm/codes.py train --overlap high --rule grpo --out $OUT --opt adam --lr 1e-6"
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
lines = []
for s in range(9):                                   # W1a, W1b: all nine seeds; the seeds that decide come first
    for win in ("1:4", "1:12"):
        lines.append(f"{VER} --clip-steps {win} --seed {s}")
for s in (0, 4, 7):                                  # W1c
    lines.append(f"{VER} --clip-steps 13:600 --seed {s}")
codes = [f"{CODES} --m {m} --warm-steps {w} --steps 1000 --seed {s}" for s in range(3) for m in (0.85, 0.97) for w in (10, 20, 30)]
codes += [f"{CODES} --m {m} --warm-steps 20 --warm-class-p {cp} --steps 1000 --seed {s}"
          for s in range(3) for m in (0.9, 0.95) for cp in ("0.9:0.1", "0.1:0.9")]
packs = ["; ".join(codes[i:i + 6]) for i in range(0, len(codes), 6)]
lines = packs + lines                                # the short codes packs go first
open("llm/jobs/w.txt", "w").write("\n".join(MEM + "; " + j for j in lines) + "\nSTOP\n")
print(len(lines), "lines:", len(packs), "codes packs of 6 runs,", len(lines) - len(packs), "grader runs")

"""Write llm/jobs/mod_long.txt and mod_short.txt: suite M, modern GRPO variants (Dr. GRPO, a REINFORCE++-style batch
baseline, an entropy bonus) on the codes and the grader, pre-registered in analysis/review/PREREG_MOD.md.
Grader runs (about 21 min each) go to mod_long.txt, codes runs (4-6 min) to mod_short.txt, lines of about TARGET
minutes, for llm/queue.sh. The settings copy suite L (L1 revival) and suite P (prevention) exactly.
usage: python llm/jobs/make_mod.py"""
POOL = "--pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json"
CODES = "python llm/codes.py train --overlap high --opt adam --lr 1e-6 --out $OUT --rule grpo --m 0.95"
VER = (f"python llm/codes.py train --task verifier --verifier-ref {POOL} --opt adam --lr 1e-6 --train-micro 4 --eval-chunk 32 "
       "--out $OUT --rule grpo")
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
ARMS = ["--adv mean", "--adv batch", "--ent-coef 0.01", "--ent-coef 0.1"]
TARGET = {"long": 21, "short": 6}   # one run per line: the queue spreads them over many hosts
jobs = {"long": [], "short": []}   # (minutes, command)

for arm in ARMS:
    for s in range(5):
        # M1: codes prevention from step 0, 1,000 steps (control: suite L's high_m0.95_grpo_adam1e-06)
        jobs["short"].append((4, f"{CODES} --eval-every 25 {arm} --seed {s}"))
        # M3: codes revival, GRPO for 300 steps, then the arm (control: L1's high_m0.95_grpo_adam1e-06_T1500)
        jobs["short"].append((6, f"{CODES} --steps 1500 --eval-every 25 --dense 295:340 --switch-at 300 "
                                 f"--switch='{arm}' --seed {s}"))
    for s in range(3):
        # M2: grader prevention at 95% (control: suite L's ver_m0.95_grpo_adam1e-06_ref_T600)
        jobs["long"].append((21, f"{VER} --m 0.95 --steps 600 --eval-every 25 {arm} --seed {s}"))
        # M4: grader revival at 99%, GRPO for 100 steps, then the arm (control: L1's ver_m0.99_grpo_adam1e-06_ref_T600)
        jobs["long"].append((21, f"{VER} --m 0.99 --steps 600 --eval-every 25 --dense 95:130 --switch-at 100 "
                                 f"--switch='{arm}' --seed {s}"))

for kind, js in jobs.items():
    js.sort(key=lambda j: -j[0])
    lines, cur, t = [], [], 0
    for mins, c in js:
        if cur and t + mins > TARGET[kind]:
            lines.append(cur)
            cur, t = [], 0
        cur.append(c)
        t += mins
    lines.append(cur)
    open(f"llm/jobs/mod_{kind}.txt", "w").write("\n".join(MEM + "; " + "; ".join(l) for l in lines) + "\nSTOP\n")
    print(kind, len(js), "runs in", len(lines), "lines; about", round(sum(m for m, _ in js) / 60, 1), "GPU-hours")

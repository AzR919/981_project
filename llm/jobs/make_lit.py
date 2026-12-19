"""Write llm/jobs/lit.txt: suite L (L1-L5), pre-registered in analysis/review/PREREG_LIT.md. Jobs are packed into
lines of about TARGET minutes (longest first) for llm/queue.sh, so a reboot loses little.
usage: python llm/jobs/make_lit.py"""
POOL = "--pool $HOME/rlvr_results/llm/pools/gsm8k_verifier.json"
CODES = "python llm/codes.py train --overlap high --opt adam --lr 1e-6 --out $OUT"
VER = f"python llm/codes.py train --task verifier --verifier-ref {POOL} --opt adam --lr 1e-6 --train-micro 4 --out $OUT"
MCQ = "python llm/codes.py train --task mcq --K 4 --train-micro 16 --opt adam --lr 1e-6 --out $OUT"
MEM = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
TARGET = 60
jobs = []   # (minutes, command)

# L1. Revival: which push revives.
L1 = ["", "--guided", "--guided-iw", "--mix-eps 0.1", "--mix-eps 0.1 --mix-is", "--adv sign"]
for sw in L1:
    for s in range(5):
        arm = f" --switch-at 300 --switch='{sw}'" if sw else ""
        jobs.append((4, f"{CODES} --rule grpo --m 0.95 --steps 1500 --eval-every 25 --dense 295:340{arm} --seed {s}"))
    for s in range(3):
        arm = f" --switch-at 100 --switch='{sw}'" if sw else ""
        jobs.append((21, f"{VER} --rule grpo --m 0.99 --steps 600 --eval-every 25 --dense 95:130{arm} --seed {s}"))

# L2. DAPO.
DAPO = "--dyn-sample --rollout-mult 4 --clip-low 0.2 --clip-high 0.28 --eval-every 6"
for s in range(3):
    for arm, div in (("--eval-every 25", 1), ("--dyn-sample --eval-every 25", 1), (DAPO, 4),
                     ("--balance --dyn-sample --eval-every 25", 1)):
        jobs.append((3, f"{CODES} --rule grpo --m 0.95 --steps {1000 // div} {arm} --seed {s}"))
        jobs.append((9, f"{MCQ} --rule grpo --m 0.9 --steps {1000 // div} {arm} --seed {s}"))
        for m in (0.9, 0.95):
            jobs.append((27, f"{VER} --rule grpo --m {m} --steps {600 // div} {arm} --seed {s}"))

# L3. RL Tango under a sustained and a fading skew (pool built at m = 0.6).
for s in range(5):
    for cp in ("0.95", "0.95:0.6:300"):
        for arm in ("", " --tango"):
            jobs.append((23, f"{VER} --rule grpo --m 0.6 --class-p {cp} --G 5 --kl-beta 0.001 --kl-dir reverse "
                             f"--steps 600 --eval-every 25{arm} --seed {s}"))

# L4. Group size.
for s in range(5):
    for m in (0.9, 0.95):
        for G in (4, 8, 16, 32):
            jobs.append((3, f"{CODES} --rule grpo --m {m} --G {G} --steps 1000 --eval-every 25 --seed {s}"))
    for G, B in ((4, 128), (16, 32), (32, 16)):
        jobs.append((3, f"{CODES} --rule grpo --m 0.95 --G {G} --batch {B} --steps 1000 --eval-every 25 --seed {s}"))
for s in range(2):
    for G in (4, 8, 16, 32):
        jobs.append((3, f"{CODES} --rule exact --m 0.95 --G {G} --steps 1000 --eval-every 25 --seed {s}"))

# L5. Pass@4 then pass@1.
P4 = "--adv rloo_k --passk 4"
for s in range(5):
    for arm in ("", P4, f"{P4} --switch-at 500 --switch='--adv grpo'"):
        jobs.append((3, f"{CODES} --rule grpo --m 0.95 --steps 1000 --eval-every 25 {arm} --seed {s}"))
        jobs.append((9, f"{MCQ} --rule grpo --m 0.9 --steps 1000 --eval-every 25 {arm} --seed {s}"))
for s in range(3):
    for arm in ("", P4, f"{P4} --switch-at 300 --switch='--adv grpo'"):
        jobs.append((21, f"{VER} --rule grpo --m 0.95 --steps 600 --eval-every 25 {arm} --seed {s}"))


def key(c):
    """The same run written two ways (shared controls between sub-suites) is run once."""
    import shlex
    t = shlex.split(c.replace("--G 8 ", ""))
    return tuple(sorted(" ".join(t[i:i + 2]) for i in range(2, len(t), 2)))


seen, uniq = set(), []
for m, c in jobs:
    if key(c) not in seen:
        seen.add(key(c))
        uniq.append((m, c))
print(len(jobs) - len(uniq), "shared controls run once")
jobs = uniq
jobs.sort(key=lambda j: -j[0])
lines, cur, t = [], [], 0
for m, c in jobs:
    if cur and t + m > TARGET:
        lines.append(cur)
        cur, t = [], 0
    cur.append(c)
    t += m
lines.append(cur)
open("llm/jobs/lit.txt", "w").write("\n".join(MEM + "; " + "; ".join(l) for l in lines) + "\nSTOP\n")
print(len(jobs), "runs in", len(lines), "lines; about", round(sum(m for m, _ in jobs) / 60), "GPU-hours")

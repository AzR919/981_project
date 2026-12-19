"""Write llm/jobs/ok2.txt: the batch-2 jobs that the 03:00 reboot on 2026-12-13 cut off. On secb1010-b01 (line 1 of
ok.txt) and secb1010-d01 (line 5) the first 4 jobs had saved, so this spreads the rest over 8 hosts by estimated
minutes. usage: python llm/jobs/make_ok2.py"""
L = open("llm/jobs/ok.txt").read().splitlines()
mem = L[0].split("; ")[0]
jobs = [c for i in (0, 4) for c in L[i].split("; ")[5:]]
est = lambda c: 18 if "--task verifier" in c else 7 if "--steps 3000" in c else 2.5
jobs.sort(key=lambda c: -est(c))
shards, load = [[] for _ in range(8)], [0] * 8
for c in jobs:
    i = load.index(min(load))
    shards[i].append(c)
    load[i] += est(c)
open("llm/jobs/ok2.txt", "w").write("\n".join(mem + "; " + "; ".join(s) for s in shards) + "\n")
print(len(jobs), "jobs; estimated minutes per host:", [round(x) for x in load])

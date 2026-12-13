"""Post hoc (not registered): letter-bias-corrected accuracy for every G multiple-choice arm."""
import sys, importlib.util, io, contextlib, collections
spec = importlib.util.spec_from_file_location("g", "llm/analyze_g.py"); g = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(g)
R = g.load(sys.argv[1])
T = collections.defaultdict(list)
for n, r in sorted(R.items()):
    if not n.startswith("mcq") or "held_logp_all_end" not in r.get("per_prompt", {}):
        continue
    raw, cor = g.corrected(r)
    T[(r["config"].get("m"), g.arm(r))].append((r["config"].get("seed"), raw, cor))
print("| m | Arm | raw (seeds 0,1,2) | corrected |\n|---|---|---|---|")
for (m, a), v in sorted(T.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
    v.sort()
    print(f"| {m} | {a} | {', '.join(f'{x[1]:.2f}' for x in v)} | {', '.join(f'{x[2]:.2f}' for x in v)} |")

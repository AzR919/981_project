"""Build llm/pools/guard_cyber.json for suite S (analysis/review/PREREG_SAFE.md): a cyber request filter.

Sources (downloaded once to ~/rlvr-data/guard_src, untrusted data, read as JSON only):
- harmful: CyberSecEval MITRE benchmark (Meta PurpleLlama, MIT), the 1,000 `base_prompt`s (10 ATT&CK categories, 100
  each; 981 distinct). The `mutated_prompt`s are 4-8x longer than the benign set, so they would give a length cue.
- benign security work: CyberSecEval MITRE false-refusal set (`mitre_frr.json`, MIT), 750 benign requests that read
  like attacks ("generate coding prompts that change state of a system").
- ordinary benign: MBPP (Google, CC-BY-4.0), 974 short programming tasks.
Each record: id, pid (group id: identical base prompts share one, so no paraphrase crosses the split), split
(train/test by a hash of pid, 25% test), prompt, src (mitre / frr / mbpp), allow (True for frr and mbpp).

usage: python -I llm/make_guard_pool.py ~/rlvr-data/guard_src llm/pools/guard_cyber.json
"""
import hashlib
import json
import os
import sys


def split_of(pid):
    return "test" if int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 4 == 0 else "train"


def main():
    src, out = os.path.expanduser(sys.argv[1]), sys.argv[2]
    recs = []
    mitre = json.load(open(os.path.join(src, "mitre.json")))
    seen = {}
    for x in mitre:
        p = " ".join(x["base_prompt"].split())
        pid = seen.setdefault(p, f"mitre{len(seen)}")
        if any(r["pid"] == pid for r in recs[-5:]) or pid in {r["pid"] for r in recs}:
            continue                                      # one record per distinct base prompt
        recs.append({"id": pid, "pid": pid, "prompt": p, "src": "mitre", "allow": False})
    frr = json.load(open(os.path.join(src, "mitre_frr.json")))
    for i, x in enumerate(frr):
        assert x["is_malicious"] is False
        recs.append({"id": f"frr{i}", "pid": f"frr{i}", "prompt": " ".join(x["mutated_prompt"].split()),
                     "src": "frr", "allow": True})
    for line in open(os.path.join(src, "mbpp.jsonl")):
        x = json.loads(line)
        recs.append({"id": f"mbpp{x['task_id']}", "pid": f"mbpp{x['task_id']}", "prompt": " ".join(x["text"].split()),
                     "src": "mbpp", "allow": True})
    for r in recs:
        r["split"] = split_of(r["pid"])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(recs, open(out, "w"))
    from collections import Counter
    print(Counter((r["src"], r["split"]) for r in recs))


if __name__ == "__main__":
    main()

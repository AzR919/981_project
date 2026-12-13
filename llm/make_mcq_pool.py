"""Write llm/pools/arc4.json: the ARC questions (Easy and Challenge, all splits) that have exactly four options.

Each entry: id, src (easy / challenge), split (train / validation / test), question, options (four texts in the
original order), answer (index 0-3 of the correct option). The N4 task (llm/codes.py --task mcq) trains on the
train and validation splits and evaluates on the test split.

usage: python llm/make_mcq_pool.py [out.json]
"""
import json
import os
import sys

from datasets import load_dataset

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "pools", "arc4.json")
pool = []
for cfg, src in (("ARC-Easy", "easy"), ("ARC-Challenge", "challenge")):
    for split in ("train", "validation", "test"):
        for x in load_dataset("allenai/ai2_arc", cfg, split=split):
            labels, texts = x["choices"]["label"], x["choices"]["text"]
            if len(texts) != 4 or x["answerKey"] not in labels:
                continue
            pool.append({"id": x["id"], "src": src, "split": split, "question": x["question"].strip(),
                         "options": [t.strip() for t in texts], "answer": labels.index(x["answerKey"])})
with open(out, "w") as f:
    json.dump(pool, f)
print(len(pool), "questions ->", out)

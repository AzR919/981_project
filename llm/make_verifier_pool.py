"""Build llm/pools/gsm8k_verifier.json for N6: GSM8K solutions sampled from the base policy, graded by the answer key.

usage (lab GPU): python llm/make_verifier_pool.py [--n 4] [--max-tokens 400]
Each record: id, pid (problem id), split, question, solution (the completion), parsed, correct. Completions cut
off at max_tokens and completions with no parsable number are dropped (a verifier should judge finished answers).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_gsm8k, prompt_text, reward, extract_answer   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=4, help="samples per problem")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "pools",
                                                  "gsm8k_verifier.json"))
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, seed=a.seed, gpu_memory_utilization=0.85)
    params = SamplingParams(n=a.n, temperature=1.0, top_p=1.0, max_tokens=a.max_tokens, seed=a.seed)
    pool, stats = [], {}
    for split in ("train", "test"):
        probs = load_gsm8k(split)
        outs = llm.generate([prompt_text(tok, q) for q in probs], params)
        kept = right = cut = unparsed = 0
        for q, o in zip(probs, outs):
            for k, c in enumerate(o.outputs):
                if c.finish_reason == "length":
                    cut += 1
                    continue
                r, parsed = reward(c.text, q["answer"])
                if not parsed:
                    unparsed += 1
                    continue
                pool.append({"id": f"{q['id']}-{k}", "pid": q["id"], "split": split, "question": q["question"],
                             "solution": c.text, "answer": q["answer"], "parsed": extract_answer(c.text), "correct": bool(r)})
                kept += 1
                right += int(r)
        stats[split] = {"problems": len(probs), "samples": len(probs) * a.n, "kept": kept, "correct": right,
                        "cut_off": cut, "unparsed": unparsed}
        print(split, stats[split], flush=True)
    with open(a.out, "w") as f:
        json.dump(pool, f)
    with open(a.out.replace(".json", "_stats.json"), "w") as f:
        json.dump({"config": vars(a), "stats": stats}, f, indent=1)


if __name__ == "__main__":
    main()

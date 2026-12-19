"""K7 (PREREG_OK prediction 13): N4 re-analysis. For GRPO runs at m = 0.5, 0.7, 0.9, training questions whose answer is
B-D: logistic regression of stuck (success < 0.01 at step 1,000) on start log-odds and m, pooled over seeds, with Wald
intervals; then per-m fits and the start success at which P(stuck) = 0.5.
usage: python llm/analyze_k7.py ~/rlvr-data/n4"""
import glob
import gzip
import json
import os
import sys

import numpy as np


def logistic(X, y, iters=100):
    """Newton-Raphson logistic regression; returns coefficients and their standard errors."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ b))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    return b, np.sqrt(np.diag(cov))


def main():
    R = {}
    for f in glob.glob(os.path.join(os.path.expanduser(sys.argv[1]), "*", "*.json.gz")):
        with gzip.open(f, "rt") as fh:
            r = json.load(fh)
        R[r["name"]] = r
    rows = []
    for m in (0.5, 0.7, 0.9):
        for s in range(3):
            pp = R[f"mcq_m{m:g}_grpo_adam1e-06_K4_s{s}"]["per_prompt"]
            cls = np.array(pp["train_cls"])
            p0 = np.clip(np.exp(pp["train_logp_start"]), 1e-12, 1 - 1e-12)
            p1 = np.exp(pp["train_logp_end"])
            for a, b in zip(p0[cls > 0], p1[cls > 0]):
                rows.append((m, s, np.log(a / (1 - a)), float(b < 0.01)))
    D = np.array(rows)
    X = np.column_stack([np.ones(len(D)), D[:, 2], D[:, 0]])
    b, se = logistic(X, D[:, 3])
    print(f"pooled, n = {len(D)}: intercept {b[0]:.2f}, start log-odds {b[1]:.3f} ± {1.96 * se[1]:.3f}, "
          f"m {b[2]:.2f} ± {1.96 * se[2]:.2f}")
    ok1 = b[1] + 1.96 * se[1] < 0 and b[2] - 1.96 * se[2] > 0
    stars = []
    for m in (0.5, 0.7, 0.9):
        d = D[D[:, 0] == m]
        bm, _ = logistic(np.column_stack([np.ones(len(d)), d[:, 2]]), d[:, 3])
        star = 1 / (1 + np.exp(bm[0] / bm[1]))       # P(stuck) = 0.5 where b0 + b1 * logodds = 0
        stars.append(star)
        bins = [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)]
        sp = 1 / (1 + np.exp(-d[:, 2]))
        rates = ", ".join(f"{lo:.1f}-{min(hi, 1):.1f}: {d[(sp >= lo) & (sp < hi), 3].mean():.2f} "
                          f"(n {int(((sp >= lo) & (sp < hi)).sum())})" for lo, hi in bins if ((sp >= lo) & (sp < hi)).any())
        print(f"m = {m}: n = {len(d)}, stuck {d[:, 3].mean():.2f}; P(stuck) = 0.5 at start success {star:.3f}; "
              f"stuck share by start success: {rates}")
    ok2 = stars[0] < stars[1] < stars[2]
    print(f"\n**Prediction 13: {'HOLDS' if ok1 and ok2 else 'FAILS'}.** coefficients {'as predicted' if ok1 else 'not as predicted'}; "
          f"50% points {', '.join(f'{x:.3f}' for x in stars)} {'increase' if ok2 else 'do not increase'}")


if __name__ == "__main__":
    main()

"""
The odds law's constant c, checked on random features straight from gradient dot products.

analysis/theory/odds_law.md derives R = c m / (1 - m) with

    c = (K - 1) k_BA / [(K - 1) k_same - (K - 2) k_diff]  =  k_BA / [k_same - (K - 2)/(K - 1) k_diff].

The second form reads per minority prompt: harm from one majority prompt (k_BA / K) over the net help from the
minority as a whole (its n_B / (K - 1) same-class partners help with weight (K - 1)/K each, its n_B (K - 2)/(K - 1)
other-minority partners hurt with weight 1/K each). check_odds_law.py compares the law with the simulator; this
script only checks the identity itself: R is computed from the per-prompt softmax gradients at the uniform start,
with no kernel algebra, and compared with c m / (1 - m). It also prints the three kernel means, so one can see
what sets c.

Features: phi = sqrt(rho) s + sqrt(1 - rho) (0.7 u_class + 0.3 noise), a shared direction s plus a class direction.

usage:
    python experiments/check_odds_identity.py
"""

import numpy as np


def softmax_grads(phi, labels, K, W):
    G = []
    for x, c in zip(phi, labels):
        z = W @ x
        pi = np.exp(z - z.max())
        pi /= pi.sum()
        e = np.zeros(K)
        e[c] = 1
        G.append(pi[c] * np.outer(e - pi, x))
    return np.array(G)


def case(rng, K, nA, nB, rho, d=20):
    s = rng.normal(size=d)
    u = [rng.normal(size=d) for _ in range(K)]
    labels = [0] * nA + [1 + i % (K - 1) for i in range(nB)]
    phi = np.array([np.sqrt(rho) * s + np.sqrt(1 - rho) * (0.7 * u[c] + 0.3 * rng.normal(size=d)) for c in labels])
    G = softmax_grads(phi, labels, K, np.zeros((K, d)))
    A = [i for i, c in enumerate(labels) if c == 0]
    B = [i for i, c in enumerate(labels) if c != 0]
    harm = np.mean([np.sum(G[y] * G[A].sum(0)) for y in B])
    help_ = np.mean([np.sum(G[y] * G[B].sum(0)) for y in B])
    R = -harm / help_

    k = phi @ phi.T
    k_BA = k[np.ix_(B, A)].mean()
    k_same = np.mean([k[y, x] for y in B for x in B if labels[x] == labels[y]])
    k_diff = np.mean([k[y, x] for y in B for x in B if labels[x] != labels[y]]) if K > 2 else 0.0
    c = k_BA / (k_same - (K - 2) / (K - 1) * k_diff)
    m = nA / (nA + nB)
    return dict(K=K, m=m, rho=rho, k_BA=k_BA, k_same=k_same, k_diff=k_diff, c=c, R=R, pred=c * m / (1 - m),
                m_star=1 / (1 + c))


def main():
    rng = np.random.default_rng(0)
    print("| K | m | rho | k_BA | k_same | k_diff | c | R from gradients | c m/(1-m) | m* = 1/(1+c) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    worst = 0.0
    for K, nA, nB, rho in [(2, 90, 10, 0.5), (2, 90, 10, 0.9), (3, 90, 10, 0.9), (3, 60, 40, 0.5), (5, 80, 20, 0.9)]:
        r = case(rng, K, nA, nB, rho)
        worst = max(worst, abs(r["R"] / r["pred"] - 1))
        print(f"| {K} | {r['m']:.2f} | {rho} | {r['k_BA']:.2f} | {r['k_same']:.2f} | "
              f"{r['k_diff']:.2f} | {r['c']:.3f} | {r['R']:.4f} | {r['pred']:.4f} | {r['m_star']:.3f} |")
    print(f"\nLargest relative gap between R and c m/(1-m): {worst:.1e} ({'pass' if worst < 1e-9 else 'FAIL'})")


if __name__ == "__main__":
    main()

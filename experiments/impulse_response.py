"""Impulse-response (punishment) test for the converged real-data Q-learners (Calvano et al. 2020, Sec. V).

From the greedy limit path, platform `dev` is forced for one period to play its static one-shot
best response to the rival's current price; afterwards both platforms follow their greedy policies.
We record prices and per-period profit for `H` periods and compare the deviator's discounted profit
with the no-deviation counterfactual.
"""
from __future__ import annotations
import os, pickle, json, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(HERE, "..", "results", "full")
OUT = os.path.join(HERE, "..", "results", "final")
os.makedirs(OUT, exist_ok=True)

from crowdsim.full_experiments import greedy_path, _sidx


def impulse(Q, last_state, Pi, grid, dev=0, H=25, gamma=0.95, mode="static_br"):
    M = Q.shape[0]; K = len(grid)
    # reach the limit cycle first
    s = last_state
    for _ in range(200):
        a = tuple(int(Q[j, s].argmax()) for j in range(M)); s = _sidx(a, K)
    a0 = a
    # counterfactual: no deviation
    base = greedy_path(Q, M, K, s, H)
    # deviation in period 0
    a_rival = list(a0)
    if mode == "static_br":
        # deviator's best one-shot response to rivals' greedy action in the state s
        greedy_now = [int(Q[j, s].argmax()) for j in range(M)]
        prof = [Pi[tuple(greedy_now[:dev] + [k] + greedy_now[dev + 1:])][dev] for k in range(K)]
        kdev = int(np.argmax(prof))
        has_dev = kdev != greedy_now[dev]
        if not has_dev:                  # already a static best response: probe with the next best price
            order = np.argsort(prof)[::-1]; kdev = int(order[1])
    act = [int(Q[j, s].argmax()) for j in range(M)]; act[dev] = kdev
    path = [tuple(act)]
    s2 = _sidx(act, K)
    path += greedy_path(Q, M, K, s2, H - 1)
    pb = np.array([Pi[x] for x in base]); pd_ = np.array([Pi[x] for x in path])
    disc = gamma ** np.arange(H)
    return dict(has_profitable_dev=bool(has_dev), base=np.array([[grid[x] for x in a] for a in base]),
                dev=np.array([[grid[x] for x in a] for a in path]),
                prof_base=pb, prof_dev=pd_,
                gain_period0=float(pd_[0, dev] - pb[0, dev]),
                disc_gain=float(disc @ (pd_[:, dev] - pb[:, dev])),
                rival_loss=float(disc @ (pd_[:, 1 - dev] - pb[:, 1 - dev])) if M == 2 else np.nan,
                static_gain=float(pd_[0, dev] - pb[0, dev]),
                returns_to_base=bool(np.allclose(path[-5:], base[-5:])),
                periods_to_return=int(next((t for t in range(1, H) if all(np.array_equal(path[u], base[u]) for u in range(t, H))), H)))


def main():
    out = {}
    for M in (2, 3, 4):
        bank = pickle.load(open(os.path.join(FULL, f"E2_bank_M{M}.pkl"), "rb"))
        Pi = bank["Pi"]; grid = bank["grid"]
        for tag in ("", "_myopic"):
            runs = pickle.load(open(os.path.join(FULL, f"E2_q_M{M}{tag}.pkl"), "rb"))
            res = []
            for r in runs:
                if not r["memory"]:
                    continue
                for dev in range(M):
                    res.append(dict(seed=r["seed"], dev_j=dev, **impulse(r["Q"], r["last_state"], Pi, grid, dev=dev,
                                                                       gamma=0.95)))  # same evaluation discount for both
            out[f"M{M}{tag}"] = res
    pickle.dump(out, open(os.path.join(OUT, "IR_impulse.pkl"), "wb"))
    summary = {}
    for k, res_all in out.items():
        res = [x for x in res_all if x["has_profitable_dev"]]
        g0 = np.array([x["gain_period0"] for x in res]); dg = np.array([x["disc_gain"] for x in res])
        # punishment: rivals raise pay (higher m) in the period after the deviation, relative to no deviation
        rup = np.array([np.mean([x["dev"][1, j] - x["base"][1, j] for j in range(x["dev"].shape[1]) if j != x["dev_j"]])
                        for x in res])
        summary[k] = dict(n_all=len(res_all), n=len(res), gain0=float(g0.mean()), disc_gain=float(dg.mean()),
                          share_unprofitable=float((dg < 0).mean()), rival_raise_next=float(rup.mean()),
                          share_rival_raises=float((rup > 1e-9).mean()),
                          returned=float(np.mean([x["returns_to_base"] for x in res])),
                          periods_to_return=float(np.mean([x["periods_to_return"] for x in res])))
        print(k, summary[k])
    json.dump(summary, open(os.path.join(OUT, "IR_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

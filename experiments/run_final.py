"""Final-report experiments (after D1). Cached to results/final/.

E7  PACMAB on real traces: truthful vs inflated reports (RQ1), M = 2, 3, 4; max-update variant; CMAB
E8  Defences against inflated reports, under PACMAB and under D1 rival-offer learning
E9  Adaptive reporting: users learn delta with a bandit (does lying spread or die out?)
E10 RQ4 extension: complete-information benchmarks COPT, MSensing, MGS on the PACMAB contract model
(The impulse-response test is experiments/impulse_response.py.)

Run:  python -m experiments.run_final            (about 25 minutes on 8 cores)
"""
from __future__ import annotations

import os, pickle, time, sys
import multiprocessing as mp
import numpy as np
import pandas as pd

from crowdsim.mesa_model import City, CrowdsensingModel
from crowdsim.pacmab import PacmabSim, summarize as psum
from crowdsim.contract_benchmarks import ContractBenchmark
from crowdsim import full_experiments as fe

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "final")
os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(10))
WEEK = 168
_CITY = None


def city():
    global _CITY
    if _CITY is None:
        _CITY = City()
    return _CITY


def pmap(fn, jobs, procs=None):
    city()
    procs = procs or min(8, os.cpu_count() or 4)
    with mp.get_context("fork").Pool(procs) as p:
        return p.map(fn, jobs, chunksize=1)


def cached(name, fn, *a, **kw):
    path = os.path.join(OUT, name + ".pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    t = time.time(); res = fn(*a, **kw)
    pickle.dump(res, open(path, "wb")); print(f"[{name}] {time.time() - t:.0f}s", flush=True)
    return res


# ------------------------------------------------------------------ PACMAB jobs
def _pac(job):
    kw, T, burn, keep = job
    cls = ContractBenchmark if "mode" in kw else PacmabSim
    s = cls(city(), **kw).run(T, burn)
    S, df = psum(s, burn)
    full = pd.DataFrame(s.rec)
    ts = full if keep else None
    wk = np.array([s.wk_earn[w] for w in sorted(s.wk_earn)]) if kw.get("lie_start") is not None else None
    return dict(kw=kw, summary=S, earn=s.earn_window.copy(), act=s.act_window.copy(), utype=s.utype.copy(), ts=ts, wk=wk)


def run_pac(cfgs, T, burn, keep=False, seeds=SEEDS):
    return pmap(_pac, [(dict(c, seed=s), T, burn, keep) for c in cfgs for s in seeds])


# ------------------------------------------------------------------ Mesa (D1 rival-offer) jobs
def _abm(job):
    kw, T, burn, keep = job
    m = CrowdsensingModel(city(), burn_in=burn, **kw)
    for _ in range(T):
        m.step()
    s, earn, utype, df = fe.summarize(m, burn)
    return dict(kw=kw, summary=s, earn=earn, utype=utype, ts=pd.DataFrame(m.rec) if keep else None)


def run_abm(cfgs, T, burn, keep=False, seeds=SEEDS):
    return pmap(_abm, [(dict(c, seed=s, type_seed=s), T, burn, keep) for c in cfgs for s in seeds])


def main(which=("E7", "E8", "E9", "E10")):
    T, burn = 10 * WEEK, 7 * WEEK                      # PACMAB: 10 replayed weeks, last 3 measured
    if "E7" in which:
        cfgs = [dict(M=M, strategic_share=sh, delta=0.5) for M in (2, 3, 4) for sh in (0.0, 0.25, 0.5)]
        cfgs += [dict(M=2, strategic_share=0.5, delta=1.0),
                 dict(M=2, strategic_share=0.0, prune="max"), dict(M=2, strategic_share=0.5, delta=0.5, prune="max"),
                 dict(M=2, strategic_share=0.0, perceptions=False)]
        cached("E7_pacmab", run_pac, cfgs, T, burn)
        cached("E7_pacmab_ts", run_pac, [dict(M=2, strategic_share=0.0), dict(M=2, strategic_share=0.5, delta=0.5),
                                         dict(M=2, strategic_share=0.0, perceptions=False)], T, burn, True, [0, 1, 2])
        sens = [dict(M=2, win_thr=0.25), dict(M=2, win_thr=0.75), dict(M=2, bypass=0.2), dict(M=2, ucb_c=1.0)]
        cached("E7_pacmab_sens", run_pac, sens + [dict(c, strategic_share=0.5, delta=0.5) for c in sens], T, burn)
    if "E8" in which:
        d = [dict(M=2, strategic_share=sh, delta=0.5, defence=df_) for sh in (0.0, 0.5)
             for df_ in ("trim", "audit", "audit_ban", "ignore")]
        cached("E8_def_pacmab", run_pac, d, T, burn)
        base = dict(M=2, mechanism="rival", budget=300.0, delta=0.5)
        d2 = [dict(base, strategic_share=sh, **x) for sh in (0.0, 0.5)
              for x in (dict(), dict(report_agg="median"), dict(audit_p=0.1), dict(report_agg="median", audit_p=0.1))]
        cached("E8_def_rival", run_abm, d2, 5 * WEEK, 2 * WEEK)
    if "E11" in which:                                  # R-PACMAB (ours): audit-and-correct relaxes Assumption 2
        d = [dict(M=M, strategic_share=sh, delta=0.5, defence="audit_correct") for M in (2, 3, 4) for sh in (0.0, 0.5)]
        d += [dict(M=2, strategic_share=0.25, delta=0.5, defence="audit_correct"),
              dict(M=2, strategic_share=0.5, delta=1.0, defence="audit_correct")]
        d += [dict(M=2, strategic_share=0.5, delta=0.5, defence="audit_correct", audit_p=a) for a in (0.02, 0.05)]
        cached("E11_rpacmab", run_pac, d, T, burn)
    if "E12" in which:                                  # verification-free consistency check (ours)
        c = dict(defence="consistency")
        d = [dict(M=M, strategic_share=sh, delta=0.5, **c) for M in (2, 3, 4) for sh in (0.0, 0.5)]
        d += [dict(M=2, strategic_share=0.25, delta=0.5, **c), dict(M=2, strategic_share=0.5, delta=1.0, **c),
              dict(M=2, strategic_share=0.5, delta=0.5, liar_consistent=True, **c),        # liars who stay consistent
              dict(M=2, strategic_share=0.5, delta=0.5, liar_consistent=True),             # same liars, vanilla PACMAB
              dict(M=2, strategic_share=0.5, delta=0.5, defence="audit_correct", audit_p=0.0),   # R-PACMAB, no checks
              dict(M=2, strategic_share=0.0, defence="deflate"), dict(M=2, strategic_share=0.5, delta=0.5, defence="deflate")]
        cached("E12_consistency", run_pac, d, T, burn)
    if "E13" in which:                                  # follow-ups for the consistency check
        c = dict(defence="consistency")
        # (1) users who learn whether and how much to lie (daily bandit over delta in {0, .25, .5, 1})
        cached("E13_adapt", run_pac, [dict(M=2, adaptive=True), dict(M=2, adaptive=True, **c)], 20 * WEEK, 17 * WEEK, True)
        # (1b) far-sighted learners: weekly choice between truth and 50% inflation
        wk = dict(adaptive=True, adapt_block=WEEK, deltas=(0.0, 0.5))
        cached("E13_adapt_week", run_pac, [dict(M=2, **wk), dict(M=2, **wk, **c)], 40 * WEEK, 37 * WEEK, True)
        # (2) consistent liars for M = 3, 4
        cached("E13_consistent", run_pac, [dict(M=M, strategic_share=0.5, delta=0.5, liar_consistent=True, **x)
                                           for M in (3, 4) for x in (dict(), c)], T, burn)
        # time series of perception error (seeds 0-2)
        cached("E13_ts", run_pac, [dict(M=2, strategic_share=sh, delta=0.5, **x) for sh in (0.0, 0.5) for x in (dict(), c)],
               T, burn, True, [0, 1, 2])
    if "E9" in which:
        Ta = 20 * WEEK
        cached("E9_adapt_pacmab", run_pac, [dict(M=2, adaptive=True, defence=x) for x in ("none", "audit_ban")],
               Ta, 17 * WEEK, True)
        base = dict(M=2, mechanism="rival", budget=300.0, adaptive=True)
        cached("E9_adapt_rival", run_abm, [dict(base), dict(base, audit_p=0.1)], 10 * WEEK, 7 * WEEK, True)
    if "E9w" in which:                                  # farsighted learners: weekly choice between 0 and 0.5
        wk = dict(adaptive=True, adapt_block=WEEK, deltas=(0.0, 0.5))
        cached("E9w_adapt_pacmab", run_pac, [dict(M=2, **wk)], 40 * WEEK, 37 * WEEK, True)
        cached("E9w_adapt_rival", run_abm, [dict(M=2, mechanism="rival", budget=300.0, **wk)], 40 * WEEK, 37 * WEEK, True)
    if "E9t" in which:                                  # temptation: a 25% cohort starts lying at week 5
        cached("E9t_onset", run_pac, [dict(M=2, strategic_share=0.25, delta=0.5, lie_start=5 * WEEK),
                                      dict(M=2, strategic_share=0.25, delta=0.0, lie_start=5 * WEEK)], 12 * WEEK, 9 * WEEK)
    if "E10" in which:
        cached("E10_contract_bench", run_pac, [dict(M=M, mode=m) for M in (2, 3) for m in ("copt", "msensing", "mgs")],
               WEEK, 0)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("E7", "E8", "E9", "E10"))

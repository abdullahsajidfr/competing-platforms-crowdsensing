"""Complete-information hourly benchmarks on the PACMAB contract model (same users, values and grid).

copt      greedy social-welfare planner: assign (user -> platform, cell) pairs by largest value - effort;
          no payments (welfare reference, PACMAB's COPT).
msensing  MSensing-style reverse auction (Yang et al., MobiCom 2012) run independently by each platform:
          users bid their true effort for their best option, winners are chosen greedily by marginal
          value minus bid, and each winner is paid its critical bid. Users that win at several platforms
          keep the offer with the highest pay - effort (+ loyalty); the other wins are lost (collisions).
mgs       platform-proposing deferred acceptance with contracts on the 0.5..10 payment grid
          (PACMAB's modified Gale-Shapley benchmark): each platform proposes its most profitable
          feasible contracts (one per user, one per cell, within budget); a user holds the best offer and
          rejects the rest; a rejected platform must raise its pay to that user on the next proposal.
"""
from __future__ import annotations

import numpy as np

from .pacmab import PacmabSim


class ContractBenchmark(PacmabSim):
    def __init__(self, city, mode="mgs", **kw):
        super().__init__(city, **kw)
        self.mode = mode

    # value of a reading by user k at cell g for platform j (expected; complete information)
    def _vals(self, A, reach):
        M = self.M
        opts = []
        for k in A:
            cells, d = reach[k]
            cost = self.c[k] + self.kappa[k] * d * self.cell_km
            val = (1 + self.mu[:, k])[:, None] * self.W[:, cells] * self.V * self.rho / 1.5     # (M, nc)
            opts.append((cells, cost, val))
        return opts

    def step(self):
        hour = self.t % 168
        A = [k for k in range(self.N) if len(self.city.users[k]["routes"][hour])]
        reach = {k: self._reach(k, hour) for k in A}
        opts = self._vals(A, reach)
        assign = getattr(self, "_" + self.mode)(A, opts)       # list of (k, j, cell, pay, cost, value)
        spend = np.zeros(self.M); revenue = np.zeros(self.M); acc = np.zeros(self.M)
        covered = np.zeros(self.city.G, bool); nets = np.zeros(self.N); actf = np.zeros(self.N, bool)
        actf[A] = True
        for k, j, g, pay, cost, val in assign:
            spend[j] += pay; revenue[j] += val; acc[j] += 1; covered[g] = True; nets[k] = pay - cost
        self.earn += nets; self.act_hours += actf
        if self.measuring:
            self.earn_window += nets; self.act_window += actf
        rec = dict(t=self.t, active=len(A), coverage=covered.mean(), low_cov=covered[self.city.low_traffic].mean(),
                   user_net=nets.sum(), strat_share=np.nan, mean_delta=np.nan)
        offers = getattr(self, "_offers", acc)
        for j in range(self.M):
            rec[f"spend{j}"] = spend[j]; rec[f"rev{j}"] = revenue[j]; rec[f"profit{j}"] = revenue[j] - spend[j]
            rec[f"offers{j}"] = offers[j]; rec[f"acc{j}"] = acc[j]; rec[f"coll{j}"] = offers[j] - acc[j]
        for ty in ("honest", "loyal", "strategic"):
            m = actf & (self.utype == ty)
            rec[f"net_{ty}"] = nets[m].mean() if m.any() else np.nan
        self.rec.append(rec); self.t += 1

    # ------------------------------------------------------------------ COPT
    def _copt(self, A, opts):
        trip = []
        for a, (cells, cost, val) in enumerate(opts):
            for j in range(self.M):
                for c in range(len(cells)):
                    w = val[j, c] - cost[c]
                    if w > 0:
                        trip.append((w, a, j, cells[c], cost[c], val[j, c]))
        trip.sort(key=lambda x: -x[0])
        used_u = set(); used_c = set(); out = []
        for w, a, j, g, cost, v in trip:
            if a in used_u or (j, g) in used_c:
                continue
            used_u.add(a); used_c.add((j, g)); out.append((A[a], j, g, 0.0, cost, v))
        self._offers = np.array([sum(1 for x in out if x[1] == j) for j in range(self.M)], float)
        return out

    # ------------------------------------------------------------------ MSensing
    def _greedy(self, j, arr, excl=-1, track=None):
        """Vectorised greedy winner selection for platform j over padded option arrays
        arr = (cells, cost, val_j) of shape (nA, k). Returns winners [(a, cell, bid, value)] and, if `track`
        = (cell, value) is given, the critical bid of the excluded bidder along the run without it."""
        cells, cost, val = arr
        score = val - cost
        alive = np.isfinite(score)
        if excl >= 0:
            alive[excl] = False
        covered = []; winners = []; crit = 0.0
        while True:
            sc = np.where(alive, score, -np.inf)
            if covered:
                sc = np.where(np.isin(cells, covered), -np.inf, sc)
            idx = int(np.argmax(sc)); s_best = sc.flat[idx]
            if track is not None:
                tc, tv = track
                if tc not in covered:
                    thr = tv if not np.isfinite(s_best) or s_best <= 0 else tv - s_best
                    crit = max(crit, min(thr, tv))
            if not np.isfinite(s_best) or s_best <= 0:
                break
            a, c = divmod(idx, cells.shape[1])
            winners.append((a, int(cells[a, c]), float(cost[a, c]), float(val[a, c])))
            alive[a] = False; covered.append(int(cells[a, c]))
        return winners, crit

    def _msensing(self, A, opts):
        res = []; offers = np.zeros(self.M); per_user = {}
        K = 3                                                      # each user's 3 best options per platform
        for j in range(self.M):
            nA = len(opts)
            cells = np.full((nA, K), -1); cost = np.full((nA, K), np.inf); val = np.full((nA, K), -np.inf)
            for a, (cl, co, va) in enumerate(opts):
                idx = np.argsort(-(va[j] - co))[:K]
                cells[a, :len(idx)] = cl[idx]; cost[a, :len(idx)] = co[idx]; val[a, :len(idx)] = va[j, idx]
            arr = (cells, cost, val)
            winners, _ = self._greedy(j, arr)
            budget = self.B
            for a, g, c0, v in winners:
                _, crit = self._greedy(j, arr, excl=a, track=(g, v))
                pay = max(crit, c0)
                if pay > budget:
                    continue
                budget -= pay; offers[j] += 1
                per_user.setdefault(a, []).append((j, g, pay, c0, v))
        for a, lst in per_user.items():
            k = A[a]
            j, g, pay, c0, v = max(lst, key=lambda x: x[2] - x[3] + self.beta[k] * (x[0] == self.home[k]))
            res.append((k, j, g, pay, c0, v))
        self._offers = offers
        return res

    # ------------------------------------------------------------------ MGS (deferred acceptance)
    def _mgs(self, A, opts):
        nA = len(A); grid = self.Pgrid[0, 0]
        pidx = np.zeros((self.M, nA), int)                        # min pay index j may offer to user a
        held = {}                                                 # a -> (j, g, pay, cost, val)
        offers = np.zeros(self.M)
        for _ in range(400):
            props = {}
            for j in range(self.M):
                cand = []
                for a, (cells, cost, val) in enumerate(opts):
                    if held.get(a, (None,))[0] == j:
                        h = held[a]; cand.append((h[4] - h[2], a, h[1], h[2], h[3], h[4], True)); continue
                    lb = self.beta[A[a]] * (j == self.home[A[a]])
                    for c in range(len(cells)):
                        # lowest grid pay that both respects earlier rejections and the user accepts (complete info)
                        pi_ = max(pidx[j, a], int(np.searchsorted(grid, cost[c] - lb - 1e-9, side="left")))
                        if pi_ >= len(grid):
                            continue
                        pay = grid[pi_]; u = val[j, c] - pay
                        if u > 0:
                            cand.append((u, a, cells[c], pay, cost[c], val[j, c], False))
                cand.sort(key=lambda x: (not x[6], -x[0]))     # held contracts are commitments: keep them first
                used_u = set(); used_c = set(); budget = self.B
                for u, a, g, pay, cost, v, is_held in cand:
                    if a in used_u or g in used_c or pay > budget:
                        continue
                    used_u.add(a); used_c.add(g); budget -= pay
                    if not is_held:
                        props.setdefault(a, []).append((j, g, pay, cost, v))
            if not props:
                break
            for a, lst in props.items():
                k = A[a]; offers[[x[0] for x in lst]] += 1
                allo = lst + ([held[a]] if a in held else [])
                best = max(allo, key=lambda x: x[2] - x[3] + self.beta[k] * (x[0] == self.home[k]))
                for x in allo:
                    if x is not best:
                        pidx[x[0], a] = max(pidx[x[0], a], int(np.searchsorted(grid, x[2], side="right")))
                held[a] = best
            # platforms whose held contracts are dropped because their own greedy set changed are handled
            # implicitly: a held contract stays until the user receives a better offer.
        self._offers = offers
        return [(A[a], j, g, pay, cost, v) for a, (j, g, pay, cost, v) in held.items()]

"""PACMAB (Dongare et al., arXiv:2605.03569) on the real Beijing traces, with strategic reporting.

Faithful elements (Alg. 2 and 3 of the paper)
  * contracts <k, z, p>: user k, task type z, payment level p (|P| = 20 levels), personalised offers;
  * each platform sends at most one offer per user per step; a user accepts at most one offer;
  * platform side: combinatorial UCB, UCB_{k,z,p} = U_hat + c sqrt(log t / L_{k,z,p}), c = 2, contracts
    chosen greedily in decreasing UCB order subject to one offer per user and the task supply;
  * perception-based pruning: payment levels whose estimated win probability
    Pr_win(p) = sum_{p' <= p} pi^{-i}_{k,z}(p') is below a threshold are removed; pi is the empirical pmf
    of rival payments reported by user k for type z; theta^i_{j,k} = max reported payment (max update);
  * acceptance/rejection counters gamma_win, gamma_lost; contracts with U_hat * win-ratio <= 0 are pruned;
  * rejection because of negative utility raises the minimum payment index P_min[k,z] by one (Alg. 1);
  * user side: epsilon-greedy bandit over task types that learns expected effort (Alg. 3).

Adaptation to our city
  * a task is a 500 m cell; task type z = weight tier of the cell for that platform (tertiles of w_jg);
  * effort type of an offer = on-route vs one-cell detour; realised effort c_k + kappa_k d + noise;
  * revenue of a reading = (1 + q) w_jg V rho / 1.5 with user-platform quality q ~ mu_jk + N(0, 0.1),
    so the expected value of a reading matches D1 (w V rho on average);
  * common payment grid P_p = 0.5 (p+1), p = 0..19 (0.5 .. 10 units, i.e. 0.1..2.0 times b), for every platform/type;
  * pi^{-i}_{k,z} is the empirical pmf of the last `window` (=10) reported rival payments for (k, z); with
    probability `bypass` (=0.05) a platform skips perception pruning for a user in a step (the epsilon-
    exploration of the paper's Alg. 1 / Assumption 4), so pruned users can be re-probed;
  * prune="max" instead prunes every level not above theta^i_{-i,k} (max update, the paper's Alg. 1 rule);
  * hourly budget B_j bounds the sum of offered payments (offers are binding if accepted);
  * rejected platforms receive the report (winner, (1 + delta_k) * payment) -- delta_k = 0 for honest users.

Defences (platform side): 'none', 'trim' (Tukey fence on reports per type), 'audit' (spot-check a share of
reports; caught users' reports are discarded and ignored), 'audit_ban' (audit + no offers for a week),
'ignore' (perceptions off = CMAB of the paper), 'consistency' (verification-free, ours: a platform compares a
user's reported rival payments with the payments at which that user actually accepts its own offers, estimates
the user's inflation factor from this revealed-preference inconsistency and deflates the user's reports by it; it
uses only reports, own offers and accept/reject outcomes), and 'audit_correct' (R-PACMAB with an oracle: a spot check reveals the
true payment, the platform estimates the user's inflation factor rho_k = report / true payment and deflates that
user's stored and future reports by it; the factor is re-estimated at every audit, so time-varying lies are tracked).

Adaptive reporting: users pick delta in DELTAS once per day with an epsilon-greedy bandit on daily earnings.
"""
from __future__ import annotations

import numpy as np

DELTAS = np.array([0.0, 0.25, 0.5, 1.0])


class PacmabSim:
    def __init__(self, city, M=2, budget=300.0, seed=0, strategic_share=0.0, delta=0.5, loyal_share=0.2,
                 beta=1.0, b=5.0, V=20.0, rho=0.5, cell_km=0.5, Z=3, P=20, ucb_c=2.0, win_thr=0.5,
                 defence="none", audit_p=0.1, ban_hours=168, adaptive=False, perceptions=True,
                 effort_noise=0.2, mu_eps=0.99, track_every=24, window=10, bypass=0.05, prune="pmf",
                 adapt_block=24, deltas=(0.0, 0.25, 0.5, 1.0), lie_start=0,
                 cons_win=10, cons_min=3, rho_max=4.0, liar_consistent=False, deflate_c=1.15):
        self.city, self.M, self.B = city, M, budget
        self.b, self.V, self.rho, self.cell_km = b, V, rho, cell_km
        self.Z, self.P, self.c_ucb, self.thr = Z, P, ucb_c, win_thr
        self.defence, self.audit_p, self.ban_hours = defence, audit_p, ban_hours
        self.adaptive, self.perceptions = adaptive, perceptions and defence != "ignore"
        self.noise, self.mu_eps = effort_noise, mu_eps
        self.window, self.bypass, self.prune = window, bypass, prune
        self.adapt_block, self.DL = adapt_block, np.asarray(deltas, float)
        self.lie_start = lie_start; self.wk_earn = {}
        self.cons_win, self.cons_min, self.rho_max = cons_win, cons_min, rho_max
        self.liar_consistent = liar_consistent
        self.rng = np.random.default_rng(1000 + seed)
        G = city.G; N = len(city.users); self.N = N
        # ---- users (same draws and nesting as the D1 Mesa model for a given seed)
        prng = np.random.default_rng(seed)
        kinds = np.array([u["kind"] for u in city.users])
        self.c = prng.uniform(1.0, 3.0, N)
        self.kappa = np.where(kinds == "taxi", prng.uniform(0.5, 2.0, N), prng.uniform(1.0, 4.0, N))
        order = prng.permutation(N)
        n_loyal = int(round(loyal_share * N)); n_strat = int(round(strategic_share * N))
        self.utype = np.array(["honest"] * N, dtype=object)
        self.utype[order[:n_loyal]] = "loyal"
        self.utype[order[n_loyal:n_loyal + n_strat]] = "strategic"
        self.home = prng.integers(M, size=N)
        self.beta = np.where(self.utype == "loyal", beta, 0.0)
        self.delta = np.where(self.utype == "strategic", delta, 0.0)
        qrng = np.random.default_rng(5000 + seed)
        self.mu = qrng.uniform(0.0, 1.0, (M, N))                     # user quality per platform
        # adaptive reporting: every non-loyal user may learn delta (honest users start truthful)
        self.adapt_mask = (self.utype != "loyal") if adaptive else np.zeros(N, bool)
        self.dq = np.zeros((N, len(self.DL))); self.dn = np.zeros((N, len(self.DL)))
        self.d_idx = np.zeros(N, int); self.day_earn = np.zeros(N); self.day_hours = np.zeros(N)
        # user effort learning (Alg. 3): types 0 = on-route, 1 = detour
        self.Chat = np.zeros((N, 2)); self.Cn = np.zeros((N, 2)); self.n_act = np.zeros(N)
        # ---- platforms
        W = city.W_all[:M]; self.W = W
        self.tier = np.zeros((M, G), int); self.wbar = np.zeros((M, Z))
        for j in range(M):
            qs = np.quantile(W[j], np.linspace(0, 1, Z + 1)[1:-1])
            self.tier[j] = np.searchsorted(qs, W[j], side="right")
            for z in range(Z):
                sel = self.tier[j] == z
                self.wbar[j, z] = W[j][sel].mean() if sel.any() else W[j].mean()
        grid = 0.5 * (np.arange(P) + 1)                                   # common grid 0.5 .. 10
        self.Pgrid = np.broadcast_to(grid, (M, Z, P)).copy()               # (M, Z, P)
        self.theta_true = (1 + self.mu)[:, :, None] * self.wbar[:, None, :] * V * rho / 1.5   # (M, N, Z)
        self.Uhat = np.zeros((M, N, Z, P)); self.L = np.zeros((M, N, Z, P)); self.A = np.zeros((M, N, Z, P))
        self.gwin = np.zeros((M, N, Z)); self.glost = np.zeros((M, N, Z)); self.pmin = np.zeros((M, N, Z), int)
        self.buf = np.full((M, N, Z, window), np.nan)                     # last `window` reported rival payments
        self.bpos = np.zeros((M, N, Z), int)
        self.theta = np.zeros((M, M, N))                                  # theta[j, i, k]: j's perception of i
        self.flag = np.zeros((M, N), bool); self.ban_until = np.zeros((M, N))
        self.corr = np.ones((M, N)); self.caught = np.zeros((M, N), bool)   # R-PACMAB inflation estimates
        # consistency defence: raw (uncorrected) reports and the ratios report / own accepted payment
        self.rawbuf = np.full((M, N, Z, window), np.nan); self.theta_raw = np.zeros((M, M, N))
        self.cratio = [[[] for _ in range(N)] for _ in range(M)]
        self.claim = np.zeros((M, N, Z))                                  # last report each user sent to j, per type
        if defence == "deflate":                                          # placebo: same factor for every user
            self.corr[:] = deflate_c
        self.rep_log = [[[] for _ in range(Z)] for _ in range(M)]
        self.t = 0; self.rec = []; self.track_every = track_every; self.perc_trace = []
        self.earn = np.zeros(N); self.earn_window = np.zeros(N); self.measuring = True
        self.act_hours = np.zeros(N); self.act_window = np.zeros(N)

    # ------------------------------------------------------------------ helpers
    def _reach(self, k, hour):
        route = self.city.users[k]["routes"][hour]
        near = np.unique(np.concatenate([self.city.nbrs[g] for g in route]))
        near = np.setdiff1d(near, route)
        cells = np.concatenate([route, near]); d = np.concatenate([np.zeros(len(route), int), np.ones(len(near), int)])
        return cells, d

    def _prwin(self, j, A):
        """Pr_win(p) for users A: empirical share of recent rival payments strictly below P_p
        (pmf variant, Alg. 2), or 1[P_p > theta] with theta the max reported rival payment (max variant)."""
        if self.prune == "max":
            th = self.theta[j][:, A].max(0)                                 # (nA,)
            return (self.Pgrid[j][None] > th[:, None, None]).astype(float)
        bf = self.buf[j][A]                                               # (nA, Z, W)
        ok = ~np.isnan(bf); n = ok.sum(-1)
        below = (np.where(ok, bf, np.inf)[..., None] < self.Pgrid[j][None, :, None, :]).sum(-2)
        return np.where(n[..., None] > 0, below / np.maximum(n[..., None], 1), 1.0)

    # ------------------------------------------------------------------ one hour
    def step(self):
        hour = self.t % 168; t1 = self.t + 1
        active = [k for k in range(self.N) if len(self.city.users[k]["routes"][hour])]
        reach = {k: self._reach(k, hour) for k in active}
        # adaptive delta: choose once per day
        if self.adaptive and self.t % self.adapt_block == 0:
            if self.t > 0:
                done = self.day_hours > 0
                r = np.where(done, self.day_earn / np.maximum(self.day_hours, 1), 0)
                i = self.d_idx
                upd = done & self.adapt_mask
                self.dn[upd, i[upd]] += 1
                self.dq[upd, i[upd]] += (r[upd] - self.dq[upd, i[upd]]) / self.dn[upd, i[upd]]
            eps = 0.1
            explore = self.rng.random(self.N) < eps
            untried = (self.dn == 0)
            greedy = np.argmax(np.where(untried, np.inf, self.dq) + 1e-9 * self.rng.random(self.dq.shape), 1)
            self.d_idx = np.where(explore, self.rng.integers(len(self.DL), size=self.N), greedy)
            self.delta = np.where(self.adapt_mask, self.DL[self.d_idx], self.delta)
            self.day_earn[:] = 0; self.day_hours[:] = 0
        A = np.array(active, int)
        offers = {k: [] for k in active}
        n_off = np.zeros(self.M); spend_off = np.zeros(self.M)
        logt = np.log(t1)
        for j in range(self.M):
            if len(A) == 0:
                break
            # tiers available to each active user
            avail = np.zeros((len(A), self.Z), bool)
            for a, k in enumerate(A):
                avail[a, np.unique(self.tier[j][reach[k][0]])] = True
            Lk = self.L[j][A]; Uk = self.Uhat[j][A]
            with np.errstate(divide="ignore", invalid="ignore"):
                bonus = np.where(Lk > 0, self.c_ucb * np.sqrt(logt / np.maximum(Lk, 1)), np.inf)
            ucb = Uk + bonus + 1e-6 * self.rng.random(Uk.shape)
            feas = avail[:, :, None] & (np.arange(self.P)[None, None, :] >= self.pmin[j][A][:, :, None])
            if self.perceptions:
                skip = self.rng.random(len(A)) < self.bypass               # perception exploration
                feas &= (self._prwin(j, A) >= self.thr) | skip[:, None, None]
            wr = self.gwin[j][A] / np.maximum(self.gwin[j][A] + self.glost[j][A], 1)
            feas &= ~((self.A[j][A] > 0) & (Uk * wr[:, :, None] <= 0))
            feas &= (self.ban_until[j][A] <= self.t)[:, None, None]
            ucb = np.where(feas, ucb, -np.inf)
            flat = ucb.reshape(len(A), -1)
            best = flat.max(1)
            order = np.argsort(-best)
            used = np.zeros(self.city.G, bool); budget = self.B
            for a in order:
                if not np.isfinite(best[a]) and best[a] < 0:
                    break
                k = A[a]; cells, d = reach[k]
                row = flat[a].copy()
                while True:
                    idx = int(np.argmax(row))
                    if not np.isfinite(row[idx]) and row[idx] < 0:
                        break
                    z, p = divmod(idx, self.P)
                    cand = np.flatnonzero((self.tier[j][cells] == z) & ~used[cells])
                    if len(cand) == 0:
                        row[z * self.P:(z + 1) * self.P] = -np.inf; continue
                    pay = self.Pgrid[j, z, p]
                    if pay > budget:
                        row[idx] = -np.inf; continue
                    ci = cand[np.lexsort((d[cand], -self.W[j][cells[cand]]))[0]]
                    g = cells[ci]; used[g] = True; budget -= pay
                    self.L[j, k, z, p] += 1
                    offers[k].append((j, g, pay, int(d[ci]), z, p))
                    n_off[j] += 1; spend_off[j] += pay
                    break
        # ---- users decide (Alg. 3)
        spend = np.zeros(self.M); revenue = np.zeros(self.M); accepted = np.zeros(self.M); collisions = np.zeros(self.M)
        covered = np.zeros(self.city.G, bool); nets = np.zeros(self.N); actf = np.zeros(self.N, bool)
        for k in active:
            actf[k] = True; self.n_act[k] += 1
            off = offers[k]
            if self.liar_consistent and self.delta[k] > 0:            # keep the lie consistent: never accept j below
                off = [o for o in off if o[2] >= self.claim[o[0], k, o[4]]]   # what one told j the rival pays
            if not off:
                continue
            est = np.array([pay - self.Chat[k, dd] + self.beta[k] * (jj == self.home[k]) for jj, g, pay, dd, z, p in off])
            eps = self.mu_eps ** self.n_act[k]
            if self.rng.random() < eps:
                w = int(self.rng.integers(len(off)))
            else:
                w = int(np.argmax(est))
                if est[w] < 0:
                    for jj, g, pay, dd, z, p in off:          # rejection due to negative utility
                        self.glost[jj, k, z] += 1
                        self.pmin[jj, k, z] = min(self.pmin[jj, k, z] + 1, self.P - 1)
                    continue
            jw, gw, payw, dw, zw, pw = off[w]
            effort = max(self.c[k] + self.kappa[k] * dw * self.cell_km + self.noise * self.rng.standard_normal(), 0.0)
            self.Cn[k, dw] += 1; self.Chat[k, dw] += (effort - self.Chat[k, dw]) / self.Cn[k, dw]
            nets[k] = payw - effort
            q = np.clip(self.mu[jw, k] + 0.1 * self.rng.standard_normal(), 0, 1)
            rev = (1 + q) * self.W[jw, gw] * self.V * self.rho / 1.5
            u = rev - payw
            self.A[jw, k, zw, pw] += 1
            self.Uhat[jw, k, zw, pw] += (u - self.Uhat[jw, k, zw, pw]) / self.A[jw, k, zw, pw]
            self.gwin[jw, k, zw] += 1
            if self.defence == "consistency":
                self._consistency(jw, k, zw, payw)
            spend[jw] += payw; revenue[jw] += rev; accepted[jw] += 1; covered[gw] = True
            rep = (1 + (self.delta[k] if self.t >= self.lie_start else 0.0)) * payw
            for jj, g, pay, dd, z, p in off:
                if jj == jw:
                    continue
                self.glost[jj, k, z] += 1; collisions[jj] += 1
                self._report(jj, jw, k, z, rep, payw)
        # ---- bookkeeping
        self.earn += nets; self.act_hours += actf
        w_ = self.t // 168
        self.wk_earn[w_] = self.wk_earn.get(w_, 0) + nets
        if self.measuring:
            self.earn_window += nets; self.act_window += actf
        if self.adaptive:
            self.day_earn += nets; self.day_hours += actf
        rec = dict(t=self.t, active=len(active), coverage=covered.mean(),
                   low_cov=covered[self.city.low_traffic].mean(), user_net=nets.sum(),
                   strat_share=float((self.delta[self.adapt_mask] > 0).mean()) if self.adaptive else np.nan,
                   mean_delta=float(self.delta[self.adapt_mask].mean()) if self.adaptive else np.nan)
        for j in range(self.M):
            rec[f"spend{j}"] = spend[j]; rec[f"rev{j}"] = revenue[j]; rec[f"profit{j}"] = revenue[j] - spend[j]
            rec[f"offers{j}"] = n_off[j]; rec[f"acc{j}"] = accepted[j]; rec[f"coll{j}"] = collisions[j]
        for ty in ("honest", "loyal", "strategic"):
            m = actf & (self.utype == ty)
            rec[f"net_{ty}"] = nets[m].mean() if m.any() else np.nan
        if self.t % self.track_every == 0:
            rec.update(self.perception_error())
        self.rec.append(rec)
        self.t += 1

    def _report(self, j, i, k, z, rep, true_pay):
        if not self.perceptions or self.flag[j, k]:
            return
        if self.defence in ("audit", "audit_ban") and self.rng.random() < self.audit_p:
            if rep > true_pay * 1.001:                         # caught inflating
                self.flag[j, k] = True
                self.buf[j, k] = np.nan; self.theta[j, :, k] = 0
                if self.defence == "audit_ban":
                    self.ban_until[j, k] = self.t + self.ban_hours
                return
        if self.defence == "audit_correct":
            if self.rng.random() < self.audit_p:
                ratio = max(rep / true_pay, 1.0) if true_pay > 0 else 1.0
                if abs(ratio - self.corr[j, k]) > 1e-3:                   # new or changed inflation factor
                    f = self.corr[j, k] / ratio
                    self.buf[j, k] *= f; self.theta[j, :, k] *= f        # re-scale stored perceptions
                    self.corr[j, k] = ratio
                if ratio > 1.001:
                    self.caught[j, k] = True
            rep = rep / self.corr[j, k]
        self.claim[j, k, z] = rep
        if self.defence == "deflate":
            rep = rep / self.corr[j, k]
        if self.defence == "consistency":
            pos = self.bpos[j, k, z] % self.window
            self.rawbuf[j, k, z, pos] = rep; self.theta_raw[j, i, k] = max(self.theta_raw[j, i, k], rep)
            rep = rep / self.corr[j, k]
        if self.defence == "trim":
            log = self.rep_log[j][z]; log.append(rep)
            if len(log) >= 20:
                q1, q3 = np.percentile(log[-500:], [25, 75])
                if rep > q3 + 1.5 * (q3 - q1):
                    return
        self.buf[j, k, z, self.bpos[j, k, z] % self.window] = rep; self.bpos[j, k, z] += 1
        self.theta[j, i, k] = max(self.theta[j, i, k], rep)

    def _consistency(self, j, k, z, pay):
        """Revealed-preference check, using only what platform j observes: k just accepted j's offer `pay` for
        type z, while k's recent reports claim the rival pays median(raw). A truthful user who takes j's offer
        usually does so because j outbid the rival, so median(raw) / pay is at most about 1. A user who inflates by
        rho shows a ratio near rho. j estimates rho_hat = clip(median of the last `cons_win` ratios, 1, rho_max)
        and deflates all of k's stored and future reports by it."""
        raw = self.rawbuf[j, k, z]
        if np.isnan(raw).all() or pay <= 0:
            return
        r = self.cratio[j][k]; r.append(float(np.nanmedian(raw)) / pay)
        if len(r) > self.cons_win:
            del r[0]
        if len(r) < self.cons_min:
            return
        new = float(np.clip(np.median(r), 1.0, self.rho_max))
        if abs(new - self.corr[j, k]) > 1e-3:
            self.corr[j, k] = new
            self.buf[j, k] = self.rawbuf[j, k] / new; self.theta[j, :, k] = self.theta_raw[j, :, k] / new
            self.caught[j, k] = new > 1.05

    def perception_error(self):
        """Signed and absolute gap between j's perception of rival i's willingness to pay for user k
        (max reported payment) and i's true expected revenue from k (max over types), over pairs observed."""
        gaps = []
        for j in range(self.M):
            for i in range(self.M):
                if i == j:
                    continue
                th = self.theta[j, i]; obs = th > 0
                if obs.any():
                    gaps.append(th[obs] - self.theta_true[i, obs].max(-1))
        out = dict(perc_signed=np.nan, perc_abs=np.nan, perc_over=np.nan, pmed_signed=np.nan, pmed_over=np.nan)
        if gaps:
            g = np.concatenate(gaps)
            out.update(perc_signed=float(g.mean()), perc_abs=float(np.abs(g).mean()), perc_over=float((g > 0).mean()))
        # decision-relevant perception: median of the recent report window vs the best rival's true value
        med = []
        for j in range(self.M):
            bf = self.buf[j]; ok = (~np.isnan(bf)).any(-1)
            if ok.any():
                mj = np.nanmedian(np.where(ok[..., None], bf, 0.0), -1)
                rival = np.max([self.theta_true[i].max(-1) for i in range(self.M) if i != j], 0)   # (N,)
                med.append((mj - rival[:, None])[ok])
        if med:
            g = np.concatenate(med)
            out.update(pmed_signed=float(g.mean()), pmed_over=float((g > 0).mean()))
        return out

    def run(self, T, burn):
        for _ in range(T):
            self.measuring = self.t >= burn
            self.step()
        return self


def summarize(sim, burn):
    import pandas as pd
    from .mesa_model import gini
    df = pd.DataFrame(sim.rec).iloc[burn:]
    M = sim.M; G = sim.city.G
    spend = sum(df[f"spend{j}"].mean() for j in range(M))
    offers = sum(df[f"offers{j}"].sum() for j in range(M)); acc = sum(df[f"acc{j}"].sum() for j in range(M))
    coll = sum(df[f"coll{j}"].sum() for j in range(M))
    e = sim.earn_window
    s = dict(coverage=df.coverage.mean(), covered_cells=df.coverage.mean() * G,
             low_covered_cells=df.low_cov.mean() * sim.city.low_traffic.sum(),
             spend_total=spend, profit_total=sum(df[f"profit{j}"].mean() for j in range(M)),
             revenue_total=sum(df[f"rev{j}"].mean() for j in range(M)),
             task_completion=acc / max(offers, 1), collision_ratio=coll / max(offers, 1),
             accepted_per_hour=acc / len(df), cells_per_100=100 * df.coverage.mean() * G / spend if spend > 1e-6 else np.nan,
             user_net_per_active_hour=e.sum() / max(sim.act_window.sum(), 1),
             welfare=sum(df[f"profit{j}"].mean() for j in range(M)) + df.user_net.mean(),
             gini_all=gini(np.maximum(e, 0)),
             perc_signed=df.perc_signed.dropna().iloc[-5:].mean() if "perc_signed" in df else np.nan,
             perc_abs=df.perc_abs.dropna().iloc[-5:].mean() if "perc_abs" in df else np.nan,
             perc_over=df.perc_over.dropna().iloc[-5:].mean() if "perc_over" in df else np.nan,
             pmed_signed=df.pmed_signed.dropna().iloc[-5:].mean() if "pmed_signed" in df else np.nan,
             pmed_over=df.pmed_over.dropna().iloc[-5:].mean() if "pmed_over" in df else np.nan,
             flagged=float((sim.flag | sim.caught).any(0)[sim.utype == "strategic"].mean()) if (sim.utype == "strategic").any() else 0.0,
             final_strat_share=float(df.strat_share.iloc[-24:].mean()) if sim.adaptive else np.nan,
             final_mean_delta=float(df.mean_delta.iloc[-24:].mean()) if sim.adaptive else np.nan)
    for j in range(M):
        s[f"spend{j}"] = df[f"spend{j}"].mean(); s[f"profit{j}"] = df[f"profit{j}"].mean()
    for ty in ("honest", "loyal", "strategic"):
        m = sim.utype == ty
        s[f"earn_{ty}"] = e[m].mean() if m.any() else np.nan
    return s, df

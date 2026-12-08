"""Vector figures and summary numbers for the final report, from results/final/ (and results/full/ for D1)."""
import os, pickle, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
R = os.path.join(ROOT, "results", "final"); RF = os.path.join(ROOT, "results", "full")
F = os.path.join(HERE, "figs"); os.makedirs(F, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1, "axes.linewidth": 0.6})
load = lambda n, d=R: pickle.load(open(os.path.join(d, n + ".pkl"), "rb"))
have = lambda n: os.path.exists(os.path.join(R, n + ".pkl"))
os.makedirs(os.path.join(HERE, "figs_png"), exist_ok=True)
save = lambda fig, n: (fig.tight_layout(pad=0.3), fig.savefig(os.path.join(F, n + ".pdf")),
                       fig.savefig(os.path.join(HERE, "figs_png", n + ".png"), dpi=200), plt.close(fig))
NUM = {}
pct = lambda a, b: (a / b - 1) * 100


def key(kw, *drop):
    return tuple(sorted((k, v) for k, v in kw.items() if k not in ("seed", "type_seed") + drop))


def index(res):
    out = {}
    for x in res:
        out.setdefault(key(x["kw"]), {})[x["kw"]["seed"]] = x
    return out


# ================================================================ E7: PACMAB and inflated reports
E7 = index(load("E7_pacmab"))
k_ = lambda **kw: key(kw)
def pac(M, sh, **extra):
    d = dict(M=M, strategic_share=sh); d.update(extra)
    if "delta" not in d and "perceptions" not in d and not (sh == 0 and "prune" in d):
        d["delta"] = 0.5
    return E7[key(d)]

rows = []
for M in (2, 3, 4):
    t = pac(M, 0.0); l25 = pac(M, 0.25)
    for sh in (0.25, 0.5):
        l = pac(M, sh)
        for s in range(10):
            liar = l25[s]["utype"] == "strategic"; hon = l[s]["utype"] == "honest"
            St, Sl = t[s]["summary"], l[s]["summary"]
            rows.append(dict(M=M, sh=sh, seed=s,
                             liar=pct(l[s]["earn"][liar].sum(), t[s]["earn"][liar].sum()),
                             honest=pct(l[s]["earn"][hon].sum(), t[s]["earn"][hon].sum()),
                             liar_abs=l[s]["earn"][liar].mean() - t[s]["earn"][liar].mean(),
                             honest_abs=l[s]["earn"][hon].mean() - t[s]["earn"][hon].mean(),
                             profit=pct(Sl["profit_total"], St["profit_total"]), spend=pct(Sl["spend_total"], St["spend_total"]),
                             cov=pct(Sl["covered_cells"], St["covered_cells"]), welfare=pct(Sl["welfare"], St["welfare"])))
lie = pd.DataFrame(rows)
g = lie.groupby(["M", "sh"]).agg(["mean", "std"]).round(2)
NUM["E7_lying"] = {f"M{M}_s{sh}": {c: float(lie[(lie.M == M) & (lie.sh == sh)][c].mean()) for c in
                                  ("liar", "honest", "liar_abs", "honest_abs", "profit", "spend", "cov", "welfare")}
                   for M in (2, 3, 4) for sh in (0.25, 0.5)}
NUM["E7_lying_signs"] = {f"M{M}_s{sh}": dict(liar_neg=int((lie[(lie.M == M) & (lie.sh == sh)].liar < 0).sum()),
                                            profit_neg=int((lie[(lie.M == M) & (lie.sh == sh)].profit < 0).sum()))
                         for M in (2, 3, 4) for sh in (0.25, 0.5)}
summ = lambda d, c: float(np.mean([x["summary"][c] for x in d.values()]))
cols = ["covered_cells", "low_covered_cells", "profit_total", "spend_total", "user_net_per_active_hour",
        "task_completion", "collision_ratio", "welfare", "pmed_signed", "pmed_over", "perc_over"]
NUM["E7_levels"] = {str(dict(k)): {c: summ(v, c) for c in cols} for k, v in E7.items()}
# delta = 1 and max-update variants (M = 2, 50%)
t2 = pac(2, 0.0)
for name, d in (("delta1", pac(2, 0.5, delta=1.0)),):
    NUM["E7_" + name] = dict(profit=float(np.mean([pct(d[s]["summary"]["profit_total"], t2[s]["summary"]["profit_total"]) for s in range(10)])),
                            liar=float(np.mean([pct(d[s]["earn"][d[s]["utype"] == "strategic"].sum(), t2[s]["earn"][d[s]["utype"] == "strategic"].sum()) for s in range(10)])))
tm = E7[key(dict(M=2, strategic_share=0.0, prune="max"))]; lm = E7[key(dict(M=2, strategic_share=0.5, delta=0.5, prune="max"))]
NUM["E7_max"] = dict(profit=float(np.mean([pct(lm[s]["summary"]["profit_total"], tm[s]["summary"]["profit_total"]) for s in range(10)])),
                     liar=float(np.mean([pct(lm[s]["earn"][lm[s]["utype"] == "strategic"].sum(), tm[s]["earn"][lm[s]["utype"] == "strategic"].sum()) for s in range(10)])),
                     cov_truth=summ(tm, "covered_cells"), profit_truth=summ(tm, "profit_total"))

ts = load("E7_pacmab_ts")
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
lab = {(0.0, True): "PACMAB, truthful", (0.5, True): "PACMAB, 50% inflate", (0.0, False): "CMAB (no perceptions)"}
for x in ts:
    kw = x["kw"]
    if x["kw"]["seed"] != 0:
        continue
    df = x["ts"]; d = df.groupby(df.t // 24).agg({"profit0": "mean", "profit1": "mean", "pmed_signed": "mean"})
    l = lab[(kw.get("strategic_share", 0.0), kw.get("perceptions", True))]
    ax[0].plot(d.index / 7, d.profit0 + d.profit1, label=l)
    if kw.get("perceptions", True):
        ax[1].plot(d.index / 7, d.pmed_signed, label=l)
ax[0].set(xlabel="week", ylabel="joint profit per hour", title="(a) platform profit while learning ($M{=}2$)", ylim=(-50, 900)); ax[0].legend(frameon=False, ncol=2, loc="upper left", fontsize=5.5)
ax[1].axhline(0, c="k", lw=0.5)
ax[1].set(xlabel="week", ylabel="perceived $-$ true rival value", title="(b) perception error (median of window)"); ax[1].legend(frameon=False)
w = 0.2
for i, M in enumerate((2, 3, 4)):
    for jj, (c, colr, lb) in enumerate((("liar", "C3", "inflating cohort"), ("honest", "C2", "honest cohort"), ("profit", "C0", "platform profit"))):
        sub = lie[(lie.M == M) & (lie.sh == 0.5)][c]
        ax[2].bar(i + (jj - 1) * w, sub.mean(), w, yerr=sub.std(), color=colr, capsize=1.5, label=lb if i == 0 else None)
ax[2].axhline(0, c="k", lw=0.5); ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["$M{=}2$", "$M{=}3$", "$M{=}4$"])
ax[2].set(ylabel="% change vs. truthful (same seeds)", title="(c) 50% inflate ($\\delta{=}0.5$)", ylim=(-70, 95)); ax[2].legend(frameon=False, ncol=1, loc="upper right", fontsize=5.5)
save(fig, "pacmab")

# ================================================================ E8: defences
if have("E8_def_pacmab"):
    D = index(load("E8_def_pacmab"))
    dd = {}
    for d in ("none", "trim", "audit", "audit_ban", "ignore"):
        rr = []
        for s in range(10):
            if d == "none":
                t, l = pac(2, 0.0)[s], pac(2, 0.5)[s]
            else:
                t = D[key(dict(M=2, strategic_share=0.0, delta=0.5, defence=d))][s]; l = D[key(dict(M=2, strategic_share=0.5, delta=0.5, defence=d))][s]
            liar = l["utype"] == "strategic"; hon = l["utype"] == "honest"
            rr.append(dict(profit_truth=t["summary"]["profit_total"], profit_lie=l["summary"]["profit_total"],
                           cov_truth=t["summary"]["covered_cells"], cov_lie=l["summary"]["covered_cells"],
                           liar=pct(l["earn"][liar].sum(), t["earn"][liar].sum()), honest=pct(l["earn"][hon].sum(), t["earn"][hon].sum()),
                           usernet_truth=t["summary"]["user_net_per_active_hour"], usernet_lie=l["summary"]["user_net_per_active_hour"],
                           flagged=l["summary"]["flagged"], pmed_over=l["summary"]["pmed_over"]))
        dd[d] = pd.DataFrame(rr).mean().to_dict()
    NUM["E8_pacmab"] = dd
if have("E8_def_rival"):
    DR = index(load("E8_def_rival"))
    lie_cache = index([x for x in load("E3_lying", RF)])
    dr = {}
    base = dict(M=2, mechanism="rival", budget=300.0, delta=0.5)
    for name, x in (("max", dict()), ("median", dict(report_agg="median")), ("audit", dict(audit_p=0.1)),
                    ("median+audit", dict(report_agg="median", audit_p=0.1))):
        t = DR[key(dict(base, strategic_share=0.0, **x))]; l = DR[key(dict(base, strategic_share=0.5, **x))]
        t0 = DR[key(dict(base, strategic_share=0.0))]
        rr = []
        for s in range(10):
            liar = l[s]["utype"] == "strategic"; hon = l[s]["utype"] == "honest"
            rr.append(dict(profit_truth=t[s]["summary"]["profit_total"], profit_lie=l[s]["summary"]["profit_total"],
                           lie_loss=pct(l[s]["summary"]["profit_total"], t[s]["summary"]["profit_total"]),
                           defence_cost=pct(t[s]["summary"]["profit_total"], t0[s]["summary"]["profit_total"]),
                           spend=pct(l[s]["summary"]["spend_total"], t[s]["summary"]["spend_total"]),
                           liar=pct(l[s]["earn"][liar].sum(), t[s]["earn"][liar].sum()), honest=pct(l[s]["earn"][hon].sum(), t[s]["earn"][hon].sum()),
                           cov_truth=t[s]["summary"]["covered_cells"], cov_lie=l[s]["summary"]["covered_cells"]))
        dr[name] = pd.DataFrame(rr).mean().to_dict()
    NUM["E8_rival"] = dr
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    names = ["none", "trim", "audit", "audit_ban", "ignore"]; X = np.arange(len(names))
    xl = ["none", "trim", "audit", "audit\n+ban", "ignore\n(CMAB)"]
    ax[0].bar(X - 0.2, [dd[n]["profit_truth"] for n in names], 0.4, label="truthful users", color="C0")
    ax[0].bar(X + 0.2, [dd[n]["profit_lie"] for n in names], 0.4, label="50% inflate", color="C1")
    ax[0].set_xticks(X); ax[0].set_xticklabels(xl)
    ax[0].set(ylabel="joint profit per hour", title="(a) PACMAB: platform profit"); ax[0].legend(frameon=False, loc="upper left")
    ax[1].bar(X - 0.2, [dd[n]["liar"] for n in names], 0.4, color="C3", label="inflating cohort")
    ax[1].bar(X + 0.2, [dd[n]["honest"] for n in names], 0.4, color="C2", label="honest cohort")
    ax[1].axhline(0, c="k", lw=0.5); ax[1].set_xticks(X); ax[1].set_xticklabels(xl)
    ax[1].set(ylabel="% earnings vs. truthful run", title="(b) PACMAB: users' earnings"); ax[1].legend(frameon=False, loc="upper right")
    ax = [None, ax[2]]
    names2 = ["max", "median", "audit", "median+audit"]; X2 = np.arange(len(names2))
    for jj, (c, colr, lb) in enumerate((("lie_loss", "C0", "platform profit"), ("liar", "C3", "inflating cohort"), ("honest", "C2", "honest cohort"))):
        ax[1].bar(X2 + (jj - 1) * 0.25, [dr[n][c] for n in names2], 0.25, color=colr, label=lb)
    ax[1].axhline(0, c="k", lw=0.5); ax[1].set_xticks(X2); ax[1].set_xticklabels(["max\n(D1)", "median", "audit\n10%", "median\n+audit"])
    ax[1].set(ylabel="% change, 50% inflate vs. truthful", title="(c) D1 rival-offer learning"); ax[1].legend(frameon=False)
    save(fig, "defences")

# ================================================================ E9: adaptive reporting
if have("E9_adapt_pacmab") and have("E9w_adapt_pacmab") and have("E9t_onset"):
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
    NUM["E9"] = {}
    def share_curve(lst, block):
        S = np.array([x["ts"].strat_share.values for x in lst]); b = np.arange(S.shape[1]) // block
        return pd.DataFrame(S.mean(0)).groupby(b).mean()[0]
    for name, lst, ls_ in (("PACMAB", load("E9_adapt_pacmab"), "-"), ("D1 rival-offer", load("E9_adapt_rival"), "--")):
        for dfn in sorted(set(str(x["kw"].get("defence", x["kw"].get("audit_p", 0))) for x in lst)):
            sel = [x for x in lst if str(x["kw"].get("defence", x["kw"].get("audit_p", 0))) == dfn]
            lbl = {"none": "no defence", "audit_ban": "audit+ban", "0": "no defence", "0.1": "audit 10%"}[dfn]
            sm = share_curve(sel, 24)
            ax[0].plot(sm.index / 7, sm.values, ls_, label=f"{name}, {lbl}")
            NUM["E9"][f"daily|{name}|{lbl}"] = dict(share_last_week=float(sm.values[-7:].mean()),
                                                     profit=float(np.mean([x["summary"]["profit_total"] for x in sel])),
                                                     usernet=float(np.mean([x["summary"]["user_net_per_active_hour"] for x in sel])))
    ax[0].axhline(0.75, c="grey", lw=0.5, ls=":"); ax[0].text(0.3, 0.70, "chance (3 of 4 levels lie)", fontsize=5.5, color="grey")
    ax[0].set(xlabel="week", ylabel="share of users with $\\delta>0$", ylim=(0, 1), title="(a) daily choice of $\\delta\\in\\{0,.25,.5,1\\}$")
    ax[0].legend(frameon=False, fontsize=5.5, loc="lower right")
    for name, lst, ls_ in (("PACMAB", load("E9w_adapt_pacmab"), "-"), ("D1 rival-offer", load("E9w_adapt_rival"), "--")):
        sm = share_curve(lst, 168)
        ax[1].plot(sm.index, sm.values, ls_, label=name)
        S = np.array([x["ts"].strat_share.values for x in lst])
        last = S[:, -168:].mean(1)
        NUM["E9"][f"weekly|{name}"] = dict(share_last_week=float(sm.values[-1]), share_last_min=float(last.min()), share_last_max=float(last.max()),
                                           share_w10_39=float(sm.values[10:].mean()))
    ax[1].axhline(0.5, c="grey", lw=0.5, ls=":"); ax[1].text(1, 0.45, "chance", fontsize=5.5, color="grey")
    ax[1].set(xlabel="week", ylabel="share of users with $\\delta=0.5$", ylim=(0, 1), title="(b) weekly choice of $\\delta\\in\\{0,0.5\\}$")
    ax[1].legend(frameon=False, fontsize=6)
    r = load("E9t_onset")
    Lr = {x["kw"]["seed"]: x for x in r if x["kw"]["delta"] == 0.5}; Tr = {x["kw"]["seed"]: x for x in r if x["kw"]["delta"] == 0.0}
    rat = np.array([(Lr[s_]["wk"][:, Lr[s_]["utype"] == "strategic"].sum(1) / Tr[s_]["wk"][:, Lr[s_]["utype"] == "strategic"].sum(1) - 1) * 100 for s_ in range(10)])
    hon = np.array([(Lr[s_]["wk"][:, Lr[s_]["utype"] == "honest"].sum(1) / Tr[s_]["wk"][:, Lr[s_]["utype"] == "honest"].sum(1) - 1) * 100 for s_ in range(10)])
    wk = np.arange(rat.shape[1])
    ax[2].errorbar(wk, rat.mean(0), yerr=rat.std(0), fmt="o-", ms=2.5, capsize=1.5, color="C3", label="cohort lies from week 5")
    ax[2].plot(wk, hon.mean(0), "s-", ms=2.5, color="C2", label="honest cohort")
    full = NUM["E7_lying"]["M2_s0.25"]["liar"]
    ax[2].axhline(full, c="C3", ls=":", lw=0.8); ax[2].text(0.2, full + 2, f"cohort lies from week 0: {full:.0f}%", fontsize=5.5, color="C3")
    ax[2].axvline(4.5, c="k", lw=0.4, ls="--"); ax[2].axhline(0, c="k", lw=0.5)
    ax[2].set(xlabel="week", ylabel="% earnings vs. same users truthful", title="(c) lying after platforms have learned", ylim=(full - 8, 8))
    ax[2].legend(frameon=False, fontsize=5.5, loc="center right")
    NUM["E9"]["onset"] = dict(liar_weeks5_11=[float(v) for v in rat.mean(0)[5:]], honest_weeks5_11=[float(v) for v in hon.mean(0)[5:]],
                              liar_after=float(rat[:, 5:].mean()), full=float(full))
    save(fig, "adaptive")

# ================================================================ Impulse response
ir = load("IR_impulse"); NUM["IR"] = json.load(open(os.path.join(R, "IR_summary.json")))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.0))
H = 15; tt = np.arange(H); disc = 0.95 ** tt
for tag, lb, mk in (("M2", "forward-looking ($\\gamma{=}0.95$)", "o-"), ("M2_myopic", "myopic ($\\gamma{=}0$)", "s--"),
                    ("M4", "forward-looking, $M{=}4$", "^:")):
    res = [x for x in ir[tag] if x["has_profitable_dev"]]
    riv = np.array([np.mean([x["dev"][:H, j] - x["base"][:H, j] for j in range(x["dev"].shape[1]) if j != x["dev_j"]], 0) for x in res])
    gain = np.array([np.cumsum(disc * (x["prof_dev"][:H, x["dev_j"]] - x["prof_base"][:H, x["dev_j"]])) for x in res])
    ax[0].plot(tt, riv.mean(0), mk, ms=2.5, label=f"{lb}, {len(res)} cases")
    ax[1].plot(tt, gain.mean(0), mk, ms=2.5, label=lb)
ax[0].axhline(0, c="k", lw=0.5); ax[1].axhline(0, c="k", lw=0.5)
ax[0].set(xlabel="periods after a one-period deviation", ylabel="rivals' $m$ minus no-deviation path", title="(a) rivals' response (pay level)")
ax[1].set(xlabel="periods after the deviation", ylabel="cumulative discounted gain", title="(b) deviator's discounted profit gain")
ax[0].legend(frameon=False); ax[1].legend(frameon=False)
save(fig, "impulse")

# ================================================================ E10 / RQ4 table
if have("E10_contract_bench"):
    C = index(load("E10_contract_bench")); NUM["E10"] = {}
    for M in (2, 3):
        for m in ("copt", "msensing", "mgs"):
            d = C[key(dict(M=M, mode=m))]
            NUM["E10"][f"M{M}_{m}"] = {c: summ(d, c) for c in ("covered_cells", "low_covered_cells", "profit_total", "spend_total",
                                                               "user_net_per_active_hour", "welfare", "cells_per_100")}
    # D1 mechanisms (congestion model) from the cached D1 runs, M = 2 and 3, B = 300
    E1 = load("E1_baseline", RF); L3 = load("E3_lying", RF)
    d1 = {}
    for M in (2, 3):
        sel = [x for x in E1 if x["kw"].get("M") == M and x["kw"].get("budget") == 300.0 and x["kw"].get("mechanism", "fixed") == "fixed"]
        d1[f"M{M}_fixed"] = sel
        d1[f"M{M}_qlearn"] = load(f"E5_qeval_M{M}", RF)
        d1[f"M{M}_rival"] = [x for x in L3 if x["kw"]["M"] == M and x["kw"]["strategic_share"] == 0 and x["kw"].get("budget") == 300.0 and x["kw"].get("update", "avg") == "avg"]
    for k, lst in d1.items():
        NUM["E10"][k] = {c: float(np.mean([x["summary"][c] for x in lst])) for c in
                         ("covered_cells", "low_covered_cells", "profit_total", "spend_total", "user_net_per_active_hour", "cells_per_100")}
    for M in (2, 3):
        NUM["E10"][f"M{M}_pacmab"] = NUM["E7_levels"][str(dict(key(dict(M=M, strategic_share=0.0, delta=0.5))))]
    NUM["E10"]["M2_cmab"] = NUM["E7_levels"][str(dict(key(dict(M=2, strategic_share=0.0, perceptions=False))))]
    for k in ("M2_pacmab", "M3_pacmab", "M2_cmab"):
        v = NUM["E10"][k]; v["cells_per_100"] = 100 * v["covered_cells"] / v["spend_total"]
    order = [("fixed", "fixed price"), ("qlearn", "Q-learning"), ("rival", "rival-offer"), ("pacmab", "PACMAB"), ("cmab", "CMAB"),
             ("msensing", "MSensing"), ("mgs", "MGS (DA)"), ("copt", "COPT")]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
    X = np.arange(len(order)); E = NUM["E10"]
    for a_, c, ttl in ((ax[0], "covered_cells", "(a) cells covered per hour"), (ax[1], "cells_per_100", "(b) cells per 100 units paid"),
                       (ax[2], "user_net_per_active_hour", "(c) user net pay per active hour")):
        vals = [E.get(f"M2_{m}", {}).get(c, np.nan) for m, _ in order]
        cols_ = ["C0"] * 3 + ["C1"] * 2 + ["C2"] * 3
        a_.bar(X, vals, color=cols_)
        a_.set_xticks(X); a_.set_xticklabels([n for _, n in order], rotation=60, ha="right"); a_.set_title(ttl)
    ax[0].text(0.02, 0.97, "blue: D1 rules (shared cells)\norange: learned contracts\ngreen: complete information", transform=ax[0].transAxes, va="top", fontsize=5.5)
    save(fig, "rq4")

# ================================================================ E11: R-PACMAB (ours) relaxes Assumption 2
if have("E11_rpacmab"):
    E8i = index(load("E8_def_pacmab")); E11 = index(load("E11_rpacmab"))
    rp = lambda M, sh, delta=0.5, **x: E11[key(dict(M=M, strategic_share=sh, delta=delta, defence="audit_correct", **x))]
    NUM["E11"] = {}
    def cmp_(d, T, l25):
        o = {}
        for c, f in (("liar", None), ("honest", None), ("profit", "profit_total"), ("welfare", "welfare"), ("cov", "covered_cells")):
            v = []
            for s in range(10):
                if c == "liar":
                    m = l25[s]["utype"] == "strategic"; v.append(pct(d[s]["earn"][m].sum(), T[s]["earn"][m].sum()))
                elif c == "honest":
                    m = d[s]["utype"] == "honest"; v.append(pct(d[s]["earn"][m].sum(), T[s]["earn"][m].sum()))
                else:
                    v.append(pct(d[s]["summary"][f], T[s]["summary"][f]))
            o[c] = float(np.mean(v)); o[c + "_sd"] = float(np.std(v))
        return o
    lev = lambda d: {c: summ(d, c) for c in cols + ["flagged"]}
    for M in (2, 3, 4):
        T, V, l25 = pac(M, 0.0), pac(M, 0.5), pac(M, 0.25)
        RT, RL = rp(M, 0.0), rp(M, 0.5)
        e = NUM["E11"][f"M{M}"] = dict(vanilla=cmp_(V, T, l25), rpac=cmp_(RL, T, l25), rpac_truth=cmp_(RT, T, l25),
                                       lev_T=lev(T), lev_V=lev(V), lev_RT=lev(RT), lev_RL=lev(RL))
        for c, f in (("profit", "profit_total"), ("welfare", "welfare"), ("cov", "covered_cells")):
            v = np.array([pct(RL[s]["summary"][f], V[s]["summary"][f]) for s in range(10)])
            e[f"gain_{c}"] = float(v.mean()); e[f"gain_{c}_wins"] = int((v > 0).sum())
    T, l25 = pac(2, 0.0), pac(2, 0.25)
    AD = E8i[key(dict(M=2, strategic_share=0.5, delta=0.5, defence="audit"))]
    IG = E8i[key(dict(M=2, strategic_share=0.5, delta=0.5, defence="ignore"))]
    NUM["E11"]["M2"].update(discard=cmp_(AD, T, l25), cmab=cmp_(IG, T, l25), lev_AD=lev(AD), lev_IG=lev(IG))
    NUM["E11"]["extra"] = {n: dict(cmp_(d, T, l25), flagged=summ(d, "flagged"), pmed=summ(d, "pmed_signed")) for n, d in (
        ("s25", rp(2, 0.25)), ("delta1", rp(2, 0.5, 1.0)), ("a002", rp(2, 0.5, audit_p=0.02)), ("a005", rp(2, 0.5, audit_p=0.05)), ("a010", rp(2, 0.5)),
        ("v_s25", pac(2, 0.25)), ("v_delta1", pac(2, 0.5, delta=1.0)))}
    _d = rp(2, 0.5, 1.0)                      # delta = 1: whole strategic cohort, as in E7_delta1
    NUM["E11"]["extra"]["delta1"]["liar_full"] = float(np.mean([pct(_d[s]["earn"][_d[s]["utype"] == "strategic"].sum(),
                                                         T[s]["earn"][_d[s]["utype"] == "strategic"].sum()) for s in range(10)]))
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2))
    X = np.arange(3); E = NUM["E11"]
    for off, nm, colr, lb in ((-0.2, "vanilla", "C3", "PACMAB"), (0.2, "rpac", "C0", "R-PACMAB (ours)")):
        ax[0].bar(X + off, [E[f"M{M}"][nm]["welfare"] for M in (2, 3, 4)], 0.4, yerr=[E[f"M{M}"][nm]["welfare_sd"] for M in (2, 3, 4)],
                  color=colr, label=lb, capsize=1.5, error_kw=dict(lw=0.6))
    ax[0].set_xticks(X); ax[0].set_xticklabels(["M = 2", "M = 3", "M = 4"]); ax[0].axhline(0, c="k", lw=0.6)
    ax[0].set_ylabel("% welfare vs. truthful PACMAB"); ax[0].set_title("(a) welfare with 50% inflating users"); ax[0].set_ylim(-22, 11); ax[0].legend(loc="upper center", ncol=2, fontsize=5.8)
    names = [("vanilla", "PACMAB"), ("discard", "audit+\ndiscard"), ("cmab", "ignore\n(CMAB)"), ("rpac", "R-PACMAB\n(ours)")]
    X2 = np.arange(len(names)); M2 = E["M2"]
    for off, c, colr, lb in ((-0.27, "liar", "C3", "inflating cohort"), (0, "honest", "C2", "honest cohort"), (0.27, "profit", "C0", "platform profit")):
        ax[1].bar(X2 + off, [M2[n][c] for n, _ in names], 0.27, color=colr, label=lb)
    ax[1].set_xticks(X2); ax[1].set_xticklabels([b for _, b in names]); ax[1].axhline(0, c="k", lw=0.6)
    ax[1].set_ylabel("% vs. truthful PACMAB"); ax[1].set_title("(b) who pays for the lie (M = 2)"); ax[1].legend(fontsize=5.5, loc="upper left")
    al = [0.0, 0.02, 0.05, 0.10]; ex = E["extra"]
    prof = [E["M2"]["vanilla"]["profit"], ex["a002"]["profit"], ex["a005"]["profit"], ex["a010"]["profit"]]
    liar = [E["M2"]["vanilla"]["liar"], ex["a002"]["liar"], ex["a005"]["liar"], ex["a010"]["liar"]]
    ax[2].plot(al, prof, "o-", ms=3, color="C0", label="platform profit"); ax[2].plot(al, liar, "s-", ms=3, color="C3", label="inflating cohort")
    ax[2].axhline(0, c="k", lw=0.6); ax[2].set_xlabel("audit probability $\\alpha$"); ax[2].set_ylabel("% vs. truthful PACMAB")
    ax[2].set_title("(c) R-PACMAB: audit rate"); ax[2].legend(loc="lower right")
    save(fig, "rpacmab")
json.dump(NUM, open(os.path.join(HERE, "numbers.json"), "w"), indent=1, default=float)
print(json.dumps(NUM, indent=1, default=float)[:6000])

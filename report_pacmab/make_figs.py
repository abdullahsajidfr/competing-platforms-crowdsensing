"""Figures and numbers for the final report (PACMAB with and without liars, and the consistency check).
Run from the repo root: python report_pacmab/make_figs.py"""
import os, json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results", "final")
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False})
C_PAC, C_PACL, C_CHK, C_CHKL, C_GREY = "#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#bbbbbb"
load = lambda n: pickle.load(open(os.path.join(RES, n + ".pkl"), "rb"))
pct = lambda a, b: 100.0 * (a - b) / b
W = 168

def sel(res, **kw):
    """runs whose kwargs equal kw exactly (ignoring seed), ordered by seed"""
    out = {}
    for r in res:
        k = {a: b for a, b in r["kw"].items() if a != "seed"}
        if k == kw:
            out[r["kw"]["seed"]] = r
    assert out, kw
    return [out[s] for s in sorted(out)]

E7, E8, E12 = load("E7_pacmab"), load("E8_def_pacmab"), load("E12_consistency")
E13c, E13a, E13w, E13ts, E7ts = load("E13_consistent"), load("E13_adapt"), load("E13_adapt_week"), load("E13_ts"), load("E7_pacmab_ts")
CHK = dict(defence="consistency")

def runs(M, sh, check=False, consistent=False, delta=0.5):
    kw = dict(M=M, strategic_share=sh, delta=delta)
    if consistent: kw["liar_consistent"] = True
    if check: kw.update(CHK)
    for src in (E12, E13c, E7):
        try: return sel(src, **kw)
        except AssertionError: pass
    raise KeyError(kw)

liar_mask = {M: [r["utype"] == "strategic" for r in runs(M, 0.5)] for M in (2, 3, 4)}
hon_mask = {M: [r["utype"] == "honest" for r in runs(M, 0.5)] for M in (2, 3, 4)}

def summ(d, f): return float(np.mean([r["summary"][f] for r in d]))
def rel(d, base, f):
    v = np.array([pct(a["summary"][f], b["summary"][f]) for a, b in zip(d, base)]); return float(v.mean()), float(v.std()), int((v > 0).sum())
def coh(d, base, mask):
    v = np.array([pct(a["earn"][m].sum(), b["earn"][m].sum()) for a, b, m in zip(d, base, mask)]); return float(v.mean()), float(v.std())

NUM = {}
cols = dict(profit="profit_total", welfare="welfare", cells="covered_cells", usernet="user_net_per_active_hour",
            completion="task_completion", collisions="collision_ratio", pmed="pmed_signed", pover="pmed_over")
for M in (2, 3, 4):
    T = runs(M, 0.0); conds = {"pac_truth": T, "pac_liars": runs(M, 0.5), "chk_truth": runs(M, 0.0, True),
                               "chk_liars": runs(M, 0.5, True), "chk_cons": runs(M, 0.5, True, True), "pac_cons": runs(M, 0.5, False, True)}
    e = NUM[f"M{M}"] = {}
    for n, d in conds.items():
        o = {c: summ(d, f) for c, f in cols.items()}
        for c in ("profit", "welfare", "cells"):
            o[c + "_rel"], o[c + "_sd"], _ = rel(d, T, cols[c])
        o["liars_rel"], o["liars_sd"] = coh(d, T, liar_mask[M]); o["honest_rel"], _ = coh(d, T, hon_mask[M])
        e[n] = o
    for c in ("profit", "welfare", "cells"):                  # check vs PACMAB, both with liars
        m, s, w = rel(conds["chk_liars"], conds["pac_liars"], cols[c]); e[f"gain_{c}"] = m; e[f"gain_{c}_wins"] = w
        e[f"liecost_pac_{c}"] = rel(conds["pac_liars"], T, cols[c])[0]
        e[f"liecost_chk_{c}"], e[f"liecost_chk_{c}_sd"], _ = rel(conds["chk_liars"], conds["chk_truth"], cols[c])
        e[f"liecost_pac_{c}_sd"] = rel(conds["pac_liars"], T, cols[c])[1]
    # does lying pay? liar cohort, lying vs truthful, under the same scheme
    e["pay_pac_plain"] = coh(conds["pac_liars"], T, liar_mask[M])[0]
    e["pay_pac_cons"] = coh(conds["pac_cons"], T, liar_mask[M])[0]
    e["pay_chk_plain"] = coh(conds["chk_liars"], conds["chk_truth"], liar_mask[M])[0]
    e["pay_chk_cons"] = coh(conds["chk_cons"], conds["chk_truth"], liar_mask[M])[0]
    e["pay_sd"] = {k: coh(conds[a], conds[b], liar_mask[M])[1] for k, a, b in
                   (("pac_plain", "pac_liars", "pac_truth"), ("pac_cons", "pac_cons", "pac_truth"),
                    ("chk_plain", "chk_liars", "chk_truth"), ("chk_cons", "chk_cons", "chk_truth"))}
# robustness (M = 2)
T2 = runs(2, 0.0); CT2 = runs(2, 0.0, True)
rob = {}
for n, d, base in (("pac_s25", runs(2, 0.25), T2), ("chk_s25", runs(2, 0.25, True), T2), ("pac_d1", runs(2, 0.5, delta=1.0), T2),
                   ("chk_d1", runs(2, 0.5, True, delta=1.0), T2), ("chk_s25_vs_chk", runs(2, 0.25, True), CT2), ("chk_d1_vs_chk", runs(2, 0.5, True, delta=1.0), CT2)):
    rob[n] = dict(profit=rel(d, base, "profit_total")[0], welfare=rel(d, base, "welfare")[0])
d1 = runs(2, 0.5, delta=1.0); md1 = [r["utype"] == "strategic" for r in d1]
rob["pay_pac_d1"] = coh(d1, T2, md1)[0]; rob["pay_chk_d1"] = coh(runs(2, 0.5, True, delta=1.0), CT2, md1)[0]
rob["placebo_truth"] = dict(profit=rel(sel(E12, M=2, strategic_share=0.0, defence="deflate"), T2, "profit_total")[0])
rob["alpha0"] = dict(profit=rel(sel(E12, M=2, strategic_share=0.5, delta=0.5, defence="audit_correct", audit_p=0.0), T2, "profit_total")[0])
cm = sel(E8, M=2, strategic_share=0.0, delta=0.5, defence="ignore")
rob["cmab"] = {c: summ(cm, f) for c, f in cols.items() if c not in ("pmed", "pover")}
NUM["robust"] = rob
# adaptive users
ad = {}
for name, src in (("daily", E13a), ("weekly", E13w)):
    for d in ("none", "consistency"):
        rs = [r for r in src if r["kw"].get("defence", "none") == d]
        sh = np.array([r["ts"].strat_share.values for r in rs]); md = np.array([r["ts"].mean_delta.values for r in rs])
        nw = sh.shape[1] // W
        ad[f"{name}_{d}"] = dict(share_week=[float(np.nanmean(sh[:, w * W:(w + 1) * W])) for w in range(nw)],
                                 delta_week=[float(np.nanmean(md[:, w * W:(w + 1) * W])) for w in range(nw)],
                                 profit=summ(rs, "profit_total"), welfare=summ(rs, "welfare"), usernet=summ(rs, "user_net_per_active_hour"),
                                 final_share=summ(rs, "final_strat_share"), final_delta=summ(rs, "final_mean_delta"))
NUM["adaptive"] = ad

# ------------------------------------------------------------------ Fig: perception gap and profit over time (M = 2)
def ts_of(src, **kw): return [r["ts"] for r in sel(src, **kw)]
series = [("PACMAB, truthful", ts_of(E7ts, M=2, strategic_share=0.0), C_PAC, "-"),
          ("PACMAB, 50% liars", ts_of(E7ts, M=2, strategic_share=0.5, delta=0.5), C_PACL, "-"),
          ("check, truthful", ts_of(E13ts, M=2, strategic_share=0.0, delta=0.5, **CHK), C_CHK, "--"),
          ("check, 50% liars", ts_of(E13ts, M=2, strategic_share=0.5, delta=0.5, **CHK), C_CHKL, "--")]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
for lab, tss, col, ls in series:
    g = np.nanmean([t.set_index("t").pmed_signed.dropna().values for t in tss], 0)
    days = np.arange(len(g)) * 24 / W
    ax[0].plot(days, g, ls, color=col, lw=1.4, label=lab)
    ax[0].text(days[-1] + 0.15, g[-1], f"{g[-1]:+.1f}", color=col, va="center", fontsize=7.5)
    p = np.mean([sum(t[f"profit{j}"].values for j in range(2)) for t in tss], 0)
    pw = p[: len(p) // W * W].reshape(-1, W).mean(1)
    ax[1].plot(np.arange(1, len(pw) + 1), pw, ls, color=col, lw=1.4, marker="o", ms=2.5, label=lab)
ax[0].axhline(0, color="k", lw=0.7); ax[0].set_xlabel("week"); ax[0].set_ylabel("estimate $-$ true value")
ax[0].set_title("(a) estimate of the rival's pay (above 0 = too high)"); ax[0].set_xlim(-0.2, 11)
ax[1].set_xlabel("week"); ax[1].set_ylabel("joint profit per hour"); ax[1].set_title("(b) platform profit while learning")
ax[1].legend(loc="upper left", fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "time.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig: main results
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
e = NUM["M2"]; mets = [("profit", "platform\nprofit"), ("welfare", "social\nwelfare"), ("cells", "cells\ncovered")]
conds = [("pac_liars", "PACMAB, 50% liars", C_PACL), ("chk_truth", "check, truthful", C_CHK), ("chk_liars", "check, 50% liars", C_CHKL)]
X = np.arange(len(mets)); wdt = 0.26
for i, (n, lab, col) in enumerate(conds):
    v = [e[n][m + "_rel"] for m, _ in mets]; s = [e[n][m + "_sd"] for m, _ in mets]
    b = ax[0].bar(X + (i - 1) * wdt, v, wdt, yerr=s, color=col, label=lab, capsize=2, error_kw=dict(lw=0.7))
    for xx, vv, ss in zip(X + (i - 1) * wdt, v, s):
        ax[0].text(xx, vv + (ss + 1.5 if vv >= 0 else -ss - 1.5), f"{vv:+.0f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=7)
ax[0].axhline(0, color="k", lw=0.7); ax[0].set_xticks(X); ax[0].set_xticklabels([b for _, b in mets])
ax[0].set_ylabel("% change vs. truthful PACMAB"); ax[0].set_title("(a) $M=2$ platforms", pad=16); ax[0].set_ylim(-30, 68)
ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), fontsize=7, frameon=False, ncol=3, handlelength=1.2, columnspacing=0.8)
Ms = (2, 3, 4); X2 = np.arange(3)
ax[1].bar(X2 - 0.18, [NUM[f"M{M}"]["liecost_pac_profit"] for M in Ms], 0.36, color=C_PACL, label="PACMAB",
          yerr=[NUM[f"M{M}"]["liecost_pac_profit_sd"] for M in Ms], capsize=2, error_kw=dict(lw=0.7))
ax[1].bar(X2 + 0.18, [NUM[f"M{M}"]["liecost_chk_profit"] for M in Ms], 0.36, color=C_CHKL, label="with the check",
          yerr=[NUM[f"M{M}"]["liecost_chk_profit_sd"] for M in Ms], capsize=2, error_kw=dict(lw=0.7))
ax[1].axhline(0, color="k", lw=0.7); ax[1].set_xticks(X2); ax[1].set_xticklabels([f"$M={M}$" for M in Ms])
ax[1].set_ylabel("% profit lost to the lies"); ax[1].set_title("(b) damage done by 50% liars"); ax[1].set_ylim(-26, 2)
ax[1].legend(loc="lower right", fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "main.pdf")); plt.close(fig)

# ------------------------------------------------------------------ Fig: does lying pay?
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
lab = [("pac_plain", "PACMAB,\nplain liar"), ("pac_cons", "PACMAB,\nconsistent liar"), ("chk_plain", "check,\nplain liar"), ("chk_cons", "check,\nconsistent liar")]
X = np.arange(4); cols4 = [C_PACL, C_PACL, C_CHKL, C_CHKL]
for k, M in enumerate(Ms):
    v = [NUM[f"M{M}"][f"pay_{n}"] for n, _ in lab]
    ax[0].bar(X + (k - 1) * 0.26, v, 0.26, color=cols4, alpha=[0.45, 0.7, 1.0][k], edgecolor="k", lw=0.3)
ax[0].axhline(0, color="k", lw=0.7); ax[0].set_xticks(X); ax[0].set_xticklabels([b for _, b in lab], fontsize=7.5)
ax[0].set_ylabel("liars' earnings vs. telling the truth (%)"); ax[0].set_title("(a) lying never pays (light to dark: $M=2,3,4$)")
ax[0].set_ylim(-95, 8)
for nm, d, col, ls in (("PACMAB", "daily_none", C_PACL, "-"), ("with the check", "daily_consistency", C_CHKL, "--")):
    s = NUM["adaptive"][d]["share_week"]; ax[1].plot(np.arange(len(s)), [100 * x for x in s], ls, color=col, lw=1.5, label=nm)
ax[1].axhline(7.5, color="0.5", lw=0.8, ls=":"); ax[1].text(19, 9, "floor set by 10% random exploration", ha="right", fontsize=7, color="0.35")
ax[1].set_ylim(0, 100); ax[1].set_xlabel("week"); ax[1].set_ylabel("% of learning users who lie")
ax[1].set_title("(b) users who learn whether to lie ($M=2$)"); ax[1].legend(loc="center right", fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "lying.pdf")); plt.close(fig)

json.dump(NUM, open(os.path.join(HERE, "numbers.json"), "w"), indent=1)
def show(M):
    e = NUM[f"M{M}"]
    for n in ("pac_truth", "pac_liars", "chk_truth", "chk_liars", "chk_cons", "pac_cons"):
        o = e[n]; print(M, n, {k: round(o[k], 2) for k in ("profit", "welfare", "cells", "usernet", "completion", "collisions", "pmed", "pover", "profit_rel", "welfare_rel", "cells_rel", "liars_rel", "honest_rel")})
    print(M, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e.items() if not isinstance(v, dict)})
for M in Ms: show(M)
print(json.dumps(NUM["robust"], indent=0)[:1500])
print({k: {a: (round(b, 3) if isinstance(b, float) else None) for a, b in v.items() if not isinstance(b, list)} for k, v in NUM["adaptive"].items()})

# ------------------------------------------------------------------ Fig: data (city and users)
import sys; sys.path.insert(0, os.path.join(HERE, ".."))
from crowdsim.mesa_model import City
city = City(); shape = (city.rows, city.cols)
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
for k, (v, t) in enumerate([(np.log1p(city.taxi_visits), "(a) taxi user-hours per cell (log)"),
                            (np.log1p(city.ped_visits), "(b) pedestrian user-hours per cell (log)")]):
    pc = ax[k].pcolormesh(v.reshape(shape), cmap="magma"); ax[k].set_title(t, fontsize=8)
    fig.colorbar(pc, ax=ax[k], fraction=.046); ax[k].set_aspect("equal"); ax[k].set_xticks([]); ax[k].set_yticks([])
act = np.array([[len(r) > 0 for r in u["routes"]] for u in city.users]); kinds = np.array([u["kind"] for u in city.users])
ax[2].plot(act[kinds == "taxi"].sum(0), color=C_CHK, lw=1.1, label="taxis"); ax[2].plot(act[kinds == "ped"].sum(0), color="#ff7f0e", lw=1.1, label="pedestrians")
ax[2].set(xlabel="hour of the week", ylabel="active users"); ax[2].set_title("(c) active users per hour", fontsize=8); ax[2].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "data.pdf")); plt.close(fig)

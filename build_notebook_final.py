"""Builds simulation_final.ipynb (final-report experiments). Run: python build_notebook_final.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))

md("""# Competing Platforms in Mobile Crowdsensing: final-report experiments
Abdullah Sajid, Mishal Sagar. LUMS, EE567/CS6315 Multiagent Systems.

This notebook covers the work after D1 (see `simulation_full.ipynb` for D1):

| | Experiment | Question |
|-|-|-|
| E7 | Faithful **PACMAB** (Dongare et al., arXiv:2605.03569) on the Beijing traces, truthful vs. inflated reports | RQ1 |
| E8 | **Defences**: trimming / median, spot-check audits, audit + ban, ignoring reports | RQ1 |
| E9 | **Adaptive reporting**: users learn how much to inflate with a bandit; lying that starts after platforms have learned | RQ1 |
| IR | **Impulse-response (punishment) test** on the converged Q-learners | RQ2 |
| E10 | Complete-information benchmarks **COPT, MSensing, MGS (deferred acceptance)** | RQ4 |

Cached results in `results/final/` make this notebook run in about a minute. Delete that folder to recompute everything (about 45 minutes on 8 cores).""")
md("## Colab setup (skip when running locally)")
code("""import os, sys
if "google.colab" in sys.modules and not os.path.exists("crowdsim"):
    !git clone -q https://github.com/abdullahsajidfr/competing-platforms-crowdsensing.git
    %cd competing-platforms-crowdsensing
    !pip -q install "mesa>=3.1"
""")
code("""import json, pickle, sys, numpy as np, pandas as pd
from IPython.display import IFrame, display, Markdown
pd.set_option("display.width", 200)
from experiments import run_final, impulse_response
run_final.main(("E7", "E8", "E9", "E9w", "E9t", "E10"))   # loads caches or recomputes
impulse_response.main()
!{sys.executable} report_final/make_figs.py > /dev/null
N = json.load(open("report_final/numbers.json"))
from IPython.display import Image
def show(name):
    display(Image(f"report_final/figs_png/{name}.png", width=1000))
""")
md("""## E7: PACMAB on real traces
Each platform runs a combinatorial UCB bandit over contracts *(user, task tier, pay level)* with 20 pay levels, prunes
contracts it is unlikely to win (from the distribution of rival payments reported by that user), and users learn their
effort with an epsilon-greedy bandit. CMAB is the same learner without perceptions. Implementation: `crowdsim/pacmab.py`.""")
code("""lv = pd.DataFrame(N["E7_levels"]).T
lv[["covered_cells","profit_total","spend_total","user_net_per_active_hour","task_completion","collision_ratio","welfare","pmed_signed"]].round(2)""")
md("Matched comparison with the same seeds and users (50% or 25% of users inflate by 50%):")
code("""pd.DataFrame(N["E7_lying"]).T.round(1)""")
code("""show("pacmab")""")
md("""**Reading.** Under PACMAB, inflating users *lose* 42-54% of their earnings: an inflated report convinces the rival
that the user costs more than it is worth, so the rival stops bidding (Proposition 5 in the report). Honest users gain,
and platforms lose 7-20% of profit. Under the D1 per-cell outbid rule the same lie *paid* (+12.8%).""")
md("## E8: defences")
code("""display(Markdown("**PACMAB** (50% inflate vs truthful, same defence)")); display(pd.DataFrame(N["E8_pacmab"]).T.round(2))
display(Markdown("**D1 rival-offer learning**")); display(pd.DataFrame(N["E8_rival"]).T.round(2))""")
code("""show("defences")""")
md("""## E9: adaptive reporting
Users choose their inflation with an epsilon-greedy bandit, daily (4 levels) or weekly (truthful vs. 50%). Panel (c) lets a
25% cohort start lying only after platforms have learned.""")
code("""pd.DataFrame({k: v for k, v in N["E9"].items() if k != "onset"}).T.round(3)""")
code("""show("adaptive")""")
md("## Impulse-response test for the Q-learners (RQ2)")
code("""pd.DataFrame(N["IR"]).T.round(2)""")
code("""show("impulse")""")
md("## E10: complete-information benchmarks (RQ4)")
code("""pd.DataFrame(N["E10"]).T.round(2)""")
code("""show("rq4")""")
md("""The written analysis, propositions and proofs are in the final report (`report_final/main.pdf`).""")
nbf.write(nb, "simulation_final.ipynb")
print("ok")

# Competing Platforms in Mobile Crowdsensing

**An agent-based simulation of learning platforms and strategic users**

Abdullah Sajid, Mishal Sagar. LUMS, EE567/CS6315 Multiagent Systems.

**Final report: [`report_pacmab/main.pdf`](report_pacmab/main.pdf)** — *Competing Crowdsensing Platforms and Users Who Lie: Testing and Repairing PACMAB on Real Mobility Traces.*
- RQ1: what inflated rival-offer reports do to PACMAB (apps lose 16-20% of profit; liars lose 41-52%).
- RQ2: PACMAB-C, a consistency check that compares each user's reports with the offers the same user accepts. It needs no audits or rival data (`defence="consistency"` in `crowdsim/pacmab.py`). With 50% liars it earns 70-83% more profit than PACMAB, with 37-53% more welfare, in every seed for 2-4 apps; the price is more collisions.
- RQ3: lying never pays under either scheme; learning users do not discover this within 20-40 weeks.
- Reproduce: `python -m experiments.run_final E7 E8 E12 E13`, then `python report_pacmab/make_figs.py`.

Earlier reports: broader final report [`report_final/main.pdf`](report_final/main.pdf) (tag `report-v1-audit-oracle`), D1 [`report_d1/main.pdf`](report_d1/main.pdf).

Several crowdsensing apps (air quality, traffic, noise, weather) post paid sensing tasks on 500 m cells of central Beijing. Each hour, 300 real users choose one task:
- 200 taxis from T-Drive;
- 100 walkers from GeoLife.

We study four questions:
- whether users who exaggerate rival offers gain, and what it costs the apps (RQ1);
- whether learning apps raise or lower pay (RQ2);
- whether low-traffic areas are left uncovered and whether a bonus helps (RQ3);
- which pricing method gives the most coverage per unit budget (RQ4).

## Final-report additions (after D1)
- **Faithful PACMAB** (Dongare et al., [arXiv:2605.03569](https://arxiv.org/abs/2605.03569)) on the real traces: personalised contracts, combinatorial UCB, perception-based pruning, effort-learning users (`crowdsim/pacmab.py`).
- **Strategic feedback theory**: inflated reports break PACMAB's monotone perception convergence, and a large enough lie prices the liar out (Propositions 4 and 5).
- **R-PACMAB: relaxing PACMAB's truthful-reporting assumption** (Assumption 2). Platforms verify 10% of reports and correct, rather than discard, the reports of users caught inflating (Proposition 6). With 50% inflating users, R-PACMAB earns 18-22% more profit than PACMAB, with 12-21% more welfare and 10-17% more coverage, in every seed for 2-4 platforms, and stays within 2.4% of truthful PACMAB (`defence="audit_correct"`, experiment E11).
- **RQ1 for both learning rules**: lying pays under per-cell outbid learning (+13%) but backfires under PACMAB (liars -42 to -54%); platforms lose in both.
- **Defences**: trimming / median aggregation, 10% spot-check audits (+ban), ignoring reports (CMAB).
- **Adaptive reporting**: users learn how much to inflate with a bandit; lying after platforms have learned.
- **Impulse-response test**: forward-looking Q-learners punish deviations by raising pay (RQ2).
- **RQ4 benchmarks**: welfare planner (COPT), MSensing reverse auction, deferred acceptance with contracts (`crowdsim/contract_benchmarks.py`).
- Run everything with `python -m experiments.run_final E7 E8 E9 E9w E9t E10 E11` and `python -m experiments.impulse_response`; figures and numbers with `python report_final/make_figs.py`.

## Open in Colab
| Notebook | |
|-|-|
| **Final-report experiments** (PACMAB, R-PACMAB, defences, adaptive lying, punishment test, RQ4 benchmarks) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdullahsajidfr/competing-platforms-crowdsensing/blob/main/simulation_final.ipynb) |
| **Full D1 simulation** (real traces, Mesa, 2–4 apps) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdullahsajidfr/competing-platforms-crowdsensing/blob/main/simulation_full.ipynb) |
| Synthetic pilot (10×10 grid) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdullahsajidfr/competing-platforms-crowdsensing/blob/main/simulation.ipynb) |

In Colab, run the "Colab setup" cell first. It clones this repo and installs Mesa. Cached results in `results/full/` make the full notebook load in about a minute. Delete that folder to recompute everything (about 40 minutes on Colab, 11 minutes on 8 local cores).

## What's here
| Path | Contents |
|-|-|
| `simulation_final.ipynb` | Final-report experiments E7-E11 and the impulse-response test |
| `presentation/` | Final presentation slides (7-9 Dec 2026) |
| `report_final/` | Final report (LaTeX source, figures, `numbers.json` with every number quoted) |
| `crowdsim/pacmab.py` | PACMAB on the real traces, with inflated reports, defences (incl. R-PACMAB) and adaptive reporting |
| `crowdsim/contract_benchmarks.py` | COPT, MSensing and deferred-acceptance (MGS) benchmarks |
| `experiments/run_final.py`, `experiments/impulse_response.py` | Final-report experiment drivers (cached to `results/final/`) |
| `simulation_full.ipynb` | Executed D1 notebook: data, equilibrium check, and Experiments 1–5 (baseline, Q-learning, lying users, coverage bonus, method comparison) |
| `formulation.md` | The game: players, actions, utilities, Propositions 1–2, learning rules, metrics |
| `assumptions.md` | Every modelling choice, each with a reason |
| `report.md` | Results per research question, limitations, next steps |
| `crowdsim/mesa_model.py` | Mesa model: `UserAgent`, `PlatformAgent`, `CrowdsensingModel` |
| `crowdsim/full_experiments.py` | Parallel experiment drivers with caching |
| `crowdsim/env.py`, `dynamics.py`, `equilibrium.py`, `learning.py` | Pilot model, best-response and log-linear dynamics, Nash and collusive benchmarks |
| `data/prepare.py` | Builds `data/beijing_week.pkl` from the raw T-Drive and GeoLife files |
| `results/` | Cached runs and figures |
| `simulation.ipynb`, `report_pilot.md` | Earlier synthetic pilot |

## Run locally
```bash
pip install -r requirements.txt
jupyter notebook simulation_full.ipynb
```

## Data
`data/beijing_week.pkl` already holds the processed week, so the raw data is only needed to rebuild it. To rebuild:
1. Download the [T-Drive sample](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/) to `data/raw/tdrive_full.zip`.
2. Download [GeoLife 1.3](https://www.microsoft.com/en-us/download/details.aspx?id=52367) and unzip it into `data/raw/geolife/`.
3. Run `python -m data.prepare --taxis 200 --peds 100`.

Please cite:
- J. Yuan et al., "T-Drive: Driving directions based on taxi trajectories," ACM SIGSPATIAL GIS, 2010.
- Y. Zheng, X. Xie, W.-Y. Ma, "GeoLife: A collaborative social networking service among user, location and trajectory," IEEE Data Eng. Bull., 2010.

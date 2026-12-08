"""Build report_final/main.tex from the D1 manuscript (as in Overleaf) plus the final-report sections."""
import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "main_d1_base.tex")).read()
theory = open(os.path.join(H, "sec_theory.tex")).read()
results = open(os.path.join(H, "sec_results.tex")).read()
for name in ("sec_adaptive.tex", "sec_rq4.tex"):
    p = os.path.join(H, name)
    if os.path.exists(p):
        results = results.replace("%%ADAPTIVE%%" if "adaptive" in name else "%%RQ4%%", open(p).read())
closing = open(os.path.join(H, "sec_closing.tex")).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


# ---------------------------------------------------------------- front matter
rep(r"""\title{Competing Platforms in Mobile Crowdsensing:\\ An Agent-Based Study of Learning Platforms and Strategic Users}""",
    r"""\title{Competing Platforms in Mobile Crowdsensing:\\ PACMAB without Truthful Reporting on Real Mobility Traces}""")
rep(r"""\item \textbf{RQ1:} Do false rival offers raise users' net earnings or platform spending?""",
    r"""\item \textbf{RQ1 (main):} Does PACMAB still work when users misreport rival offers, who gains or loses, and can the truthful-reporting assumption be relaxed?""")
rep(r"""\usepackage{booktabs}""", r"""\usepackage{booktabs}
\usepackage{multirow}""")
rep(r"""Code and data: \texttt{\url{https://github.com/abdullahsajidfr/competing-platforms-crowdsensing}}}""",
    r"""Final report. Code and data: \texttt{\url{https://github.com/abdullahsajidfr/competing-platforms-crowdsensing}}}""")
i = s.index(r"\begin{abstract}"); j = s.index(r"\end{abstract}") + len(r"\end{abstract}") + 1
s = s[:i] + open(os.path.join(H, "abstract.tex")).read() + s[j:]

# ---------------------------------------------------------------- introduction
rep(r"""\item \textbf{RQ4:} Which pricing method gives the best coverage per unit budget?
\end{itemize}
""", r"""\item \textbf{RQ4:} Which pricing method gives the best coverage per unit budget?
\end{itemize}

\textbf{Contributions.} Our first deliverable (D1) built the model, proved that the users' game is a potential game and that truthful reporting is not incentive compatible, and answered RQ1--RQ4 with a simplified per-cell version of report-based learning. This final report centres on PACMAB~\cite{dongare2026pacmab} and its truthful-reporting assumption (Assumption~2).
\begin{enumerate}
\item \emph{PACMAB on our setup.} We implement PACMAB itself (personalised contracts, combinatorial UCB, perception-based pruning, effort-learning users) on the real Beijing traces. On truthful data it reproduces the paper's advantages over CMAB on collisions, completion and user pay. It does not reproduce the platform-side gain, which we trace to budgets replacing task quotas (Section~\ref{sec:pacres}).
\item \emph{What breaks without truthful reporting.} Inflated reports break the monotone perception convergence behind PACMAB's Theorem~1 (Proposition~\ref{prop:overshoot}), and a large enough lie prices the liar out of competition (Proposition~\ref{prop:exit}). In simulation, liars lose 42--50\% and PACMAB loses 16--20\% of its profit.
\item \emph{Relaxing the assumption: R-PACMAB.} We replace Assumption~2 with verifiable multiplicative misreporting and add an audit-and-correct step to PACMAB's perception update. This provably restores truthful perceptions after the first check (Proposition~\ref{prop:rpac}). In simulation R-PACMAB beats PACMAB on profit (+18--22\%), welfare and coverage in every seed, and stays within 2.4\% of truthful PACMAB (Section~\ref{sec:rpacres}).
\item \emph{Comparison with other responses.} Trimming fails, and discarding caught users' reports turns PACMAB into CMAB. Under the D1 per-cell rule, by contrast, lying pays, and a 10\% audit removes the damage.
\item \emph{Remaining research questions.} An impulse-response test shows that forward-looking Q-learning platforms punish deviations (RQ2). Complete-information benchmarks from the PACMAB paper (a welfare planner, MSensing~\cite{yang2012crowdsourcing} and deferred acceptance with contracts~\cite{hatfield2005matching}) extend RQ4.
\end{enumerate}
Sections~\ref{sec:pacmab}--\ref{sec:rpacmab} (theory) and~\ref{sec:pacres}--\ref{sec:rpacres} (results) contain the PACMAB study. The remaining sections keep the D1 model and results that it builds on.
""")

# ---------------------------------------------------------------- literature: PACMAB entry
rep(r"""\emph{Insight:} rival prices are learned from users' reports, which cost nothing to falsify. Under a max-based update, a single inflated report raises the estimate permanently. Our rival-offer learning is a simplified per-cell version of this rule, and we also test the max update.
\emph{Key findings:} platforms run combinatorial UCB bandits over payment levels and users run bandits over task efforts. The scheme is fully decentralised and reaches a hyper Nash equilibrium given the perceptions. It completes at least 41\% more tasks than the benchmarks, with 99.8\% task completion.""",
r"""\emph{Method:} each platform runs a combinatorial UCB bandit over contracts $\langle$user, task type, payment level$\rangle$ (20 levels), sends at most one offer per user, and prunes contracts whose estimated win probability is low. The win probability comes from the empirical distribution of rival payments reported by that user. A perception-aware matching algorithm with known preferences (PRISM) provides the upper benchmark. Users learn task efforts with an $\varepsilon$-greedy bandit.
\emph{Insight:} rival prices are learned from users' reports, which cost nothing to falsify. The paper's convergence result (Theorem~1) assumes truthful feedback (Assumption~2), and its proof needs the perceived rival payment never to exceed the rival's true value. Under a max-based update, a single inflated report raises the estimate permanently. Our D1 rival-offer learning is a simplified per-cell version of this rule. Section~\ref{sec:pacmab} implements the full mechanism, and Section~\ref{sec:rpacmab} relaxes Assumption~2.
\emph{Key findings:} the scheme is fully decentralised, and its perception-aware matching converges to a stable hyper Nash equilibrium given the perceptions. PACMAB reaches 99.1\% of the optimal welfare and 99.8\% task completion, with sublinear cumulative collisions. It completes at least 41\% more tasks than the benchmarks, whereas the perception-free CMAB reaches 52.9\% of the optimal welfare.""")

rep(r"""\subsection{Congestion and potential games}""",
r"""\textbf{Matching with contracts and hypergames.} Gale and Shapley's deferred acceptance~\cite{gale1962college} finds stable matchings, and Hatfield and Milgrom~\cite{hatfield2005matching} extend it to contracts that specify terms such as a payment. PACMAB's MGS benchmark is a platform-proposing version of this algorithm, which we implement in Section~\ref{sec:rq4x}. In a hypergame~\cite{bennett1977hypergames}, each player may perceive a different game; a dynamic hypergame lets these perceptions change with experience. This is how PACMAB models platforms that do not know their rivals' preferences.

\textbf{Bandits.} UCB1~\cite{auer2002ucb} adds to each arm's empirical mean an exploration bonus $\sqrt{2\log t/n}$ and achieves logarithmic regret. Combinatorial versions~\cite{chen2013cmab} select a set of arms per round, as a platform does when it sends one offer to each of many users.

\subsection{Congestion and potential games}""")

rep(r"""PACMAB~\cite{dongare2026pacmab} learns prices under truthful user feedback. We combine learning platforms whose price estimates come from possibly false user reports, a potential-game analysis of the users' side, and a simulation on real city-scale mobility. This lets us measure who gains from misreporting, whether learned pay is competitive, and where coverage fails.""",
r"""PACMAB~\cite{dongare2026pacmab} learns prices under truthful user feedback. We combine learning platforms whose price estimates come from possibly false user reports, a potential-game analysis of the users' side, and a simulation on real city-scale mobility. We study both a simple outbid rule and PACMAB itself. This lets us measure who gains from misreporting, whether learned pay is competitive and how it is sustained, and where coverage fails.""")

# ---------------------------------------------------------------- model: insert PACMAB theory before Section 3
rep(r"""% ======================================================================
\section{Simulation Setup and Results}\label{sec:setup}""", theory + r"""
% ======================================================================
\section{Simulation Setup and Results}\label{sec:setup}""")

# ---------------------------------------------------------------- setup table
rep(r"""Rival-offer runs & 10 seeds; 5 replay weeks, first 2 discarded as burn-in \\""",
r"""Rival-offer runs & 10 seeds; 5 replay weeks, first 2 discarded as burn-in \\
PACMAB & 20 pay levels $0.5,\dots,10$; 3 task tiers; UCB constant 2; win threshold 0.5; window 10\\
R-PACMAB & PACMAB plus audit-and-correct; verification probability $\alpha=0.1$ (also 0.02, 0.05)\\
PACMAB runs & 10 seeds; 10 replay weeks, first 7 discarded \\""")

# ---------------------------------------------------------------- Q-learning: pending test resolved
rep(r"""  The memoryless control shows that low pay can arise without history-dependent punishment. It does not establish whether the forward-looking learners use reward--punishment strategies; the impulse-response test is pending.""",
r"""  The memoryless control shows that low pay can arise without history-dependent punishment. Whether the forward-looking learners also punish deviations is tested in Section~\ref{sec:ir}: for $M=2$ they do.""")

# ---------------------------------------------------------------- replace insights / next steps by the new results and closing
i = s.index(r"\subsection{Insights and next steps}"); j = s.index(r"\begin{thebibliography}")
s = s[:i] + results + "\n" + closing + "\n" + s[j:]

# ---------------------------------------------------------------- bibliography
rep(r"""\end{thebibliography}""", r"""\bibitem{gale1962college} D.~Gale and L.~S. Shapley, ``College admissions and the stability of marriage,'' \emph{Amer. Math. Monthly}, vol.~69, no.~1, pp.~9--15, 1962.
\bibitem{hatfield2005matching} J.~W. Hatfield and P.~R. Milgrom, ``Matching with contracts,'' \emph{Amer. Econ. Rev.}, vol.~95, no.~4, pp.~913--935, 2005.
\bibitem{bennett1977hypergames} P.~G. Bennett, ``Toward a theory of hypergames,'' \emph{Omega}, vol.~5, no.~6, pp.~749--751, 1977.
\bibitem{auer2002ucb} P.~Auer, N.~Cesa-Bianchi, and P.~Fischer, ``Finite-time analysis of the multiarmed bandit problem,'' \emph{Mach. Learn.}, vol.~47, pp.~235--256, 2002.
\bibitem{chen2013cmab} W.~Chen, Y.~Wang, and Y.~Yuan, ``Combinatorial multi-armed bandit: General framework and applications,'' in \emph{Proc. ICML}, 2013, pp.~151--159.
\end{thebibliography}""")

open(os.path.join(H, "main.tex"), "w").write(s)
print("ok", len(s))

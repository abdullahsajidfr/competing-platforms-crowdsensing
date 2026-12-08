"""Smoke and property tests for the final-report code. Run: python -m pytest tests/test_final.py -q"""
import numpy as np
import pandas as pd
import pytest

from crowdsim.mesa_model import City
from crowdsim.pacmab import PacmabSim
from crowdsim.contract_benchmarks import ContractBenchmark


@pytest.fixture(scope="module")
def city():
    return City()


def test_pacmab_budget_and_one_offer(city):
    s = PacmabSim(city, M=2, seed=1, budget=150).run(48, 0)
    df = pd.DataFrame(s.rec)
    for j in range(2):
        assert (df[f"spend{j}"] <= 150 + 1e-9).all()          # accepted pay never exceeds the budget
        assert (df[f"acc{j}"] <= df[f"offers{j}"]).all()
    assert (df.coverage >= 0).all()


def test_truthful_max_perception_bounded_by_rival_payments(city):
    """Proposition 4(i) in the simulator: with truthful users, j's max-perception of rival i for user k never
    exceeds the largest payment i actually made to k."""
    s2 = PacmabSim(city, M=2, seed=2, prune="max")
    paid = np.zeros((2, s2.N))
    orig = s2._report
    def spy(j, i, k, z, rep, true_pay):
        paid[i, k] = max(paid[i, k], true_pay); return orig(j, i, k, z, rep, true_pay)
    s2._report = spy
    s2.run(72, 0)
    assert np.all(s2.theta[0, 1] <= paid[1] + 1e-9) and np.all(s2.theta[1, 0] <= paid[0] + 1e-9)


def test_inflated_reports_overshoot(city):
    """Proposition 4(ii): inflating users push j's perception above what the rival actually paid."""
    s = PacmabSim(city, M=2, seed=3, strategic_share=1.0, loyal_share=0.0, delta=0.5)
    paid = np.zeros((2, s.N)); orig = s._report
    def spy(j, i, k, z, rep, true_pay):
        paid[i, k] = max(paid[i, k], true_pay); return orig(j, i, k, z, rep, true_pay)
    s._report = spy
    s.run(72, 0)
    obs = paid[1] > 0
    assert np.allclose(s.theta[0, 1][obs], 1.5 * paid[1][obs])


def test_contract_benchmarks_run(city):
    for mode in ("copt", "mgs"):
        b = ContractBenchmark(city, mode=mode, M=2, seed=0).run(6, 0)
        df = pd.DataFrame(b.rec)
        if mode == "mgs":
            assert (df.spend0 <= 300 + 1e-9).all() and (df.spend1 <= 300 + 1e-9).all()
        assert (df.coverage > 0).any()


def test_rpacmab_correction_restores_true_payments(city):
    """Proposition 6(ii): after one verified report, R-PACMAB's stored and future reports equal the true payments."""
    s = PacmabSim(city, M=2, seed=4, defence="audit_correct", audit_p=0.0)
    k, z = 5, 1
    for P in (2.0, 3.0):                                   # two inflated reports, not verified
        s._report(0, 1, k, z, 1.5 * P, P)
    assert np.isclose(np.nanmax(s.buf[0, k, z]), 4.5)
    s.audit_p = 1.0
    s._report(0, 1, k, z, 1.5 * 2.5, 2.5)                  # verified: rho = 1.5 is identified
    s.audit_p = 0.0
    s._report(0, 1, k, z, 1.5 * 4.0, 4.0)                  # later report is corrected
    stored = np.sort(s.buf[0, k, z][~np.isnan(s.buf[0, k, z])])
    assert np.allclose(stored, [2.0, 2.5, 3.0, 4.0]) and np.isclose(s.theta[0, 1, k], 4.0)


def test_rpacmab_leaves_truthful_reports_unchanged(city):
    """Proposition 6(iii): with truthful users R-PACMAB never changes a report."""
    s = PacmabSim(city, M=2, seed=4, defence="audit_correct", audit_p=1.0)
    s._report(0, 1, 7, 0, 3.0, 3.0)
    assert np.isclose(np.nanmax(s.buf[0, 7, 0]), 3.0) and np.isclose(s.corr[0, 7], 1.0)


def test_consistency_check_cancels_constant_lie(city):
    """Proposition 3(ii): on the same history, a liar's corrected reports equal a truthful user's."""
    out = []
    for rho in (1.0, 1.5):
        s = PacmabSim(city, M=2, seed=4, defence="consistency")
        k, z = 5, 1
        for _ in range(3):
            s._report(0, 1, k, z, rho * 4.0, 4.0)          # rival pays 4, report rho * 4
        for _ in range(3):
            s._consistency(0, k, z, 3.5)                    # k accepts our offer of 3.5
        out.append((s.corr[0, k], np.nanmedian(s.buf[0, k, z])))
    (c_t, b_t), (c_l, b_l) = out
    assert np.isclose(c_l, 1.5 * c_t) and np.isclose(b_l, b_t) and np.isclose(b_t, 3.5)


def test_consistency_check_leaves_truthful_ratio_below_one(city):
    """A truthful user who is won above the reported rival pay gets no correction (estimate clipped at 1)."""
    s = PacmabSim(city, M=2, seed=4, defence="consistency")
    for _ in range(3):
        s._report(0, 1, 7, 0, 4.0, 4.0)
    for _ in range(3):
        s._consistency(0, 7, 0, 4.5)
    assert np.isclose(s.corr[0, 7], 1.0) and np.isclose(np.nanmax(s.buf[0, 7, 0]), 4.0)

# -*- coding: utf-8 -*-
"""Bộ unit test AIDEOM-VN (pytest) — yêu cầu 12.3(a),(c)."""
import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from production import cobb_douglas
from mcdm import topsis, entropy_weights
from m1_forecast import baseline_forecast
from m2_readiness import readiness_ranking
from m3_allocation import allocate
from m4_labor import netjob_for_mix, markov_projection
from m5_risk import risk_assessment
from engine import SCENARIOS, simulate, optimize_s5, composite_score


# ---------------------------- lõi sản xuất (M1) ----------------------------
def test_cobb_douglas_monotonic_in_inputs():
    base = cobb_douglas(27500, 54, 20, 86, 30, 35)
    assert cobb_douglas(30000, 54, 20, 86, 30, 35) > base
    assert cobb_douglas(27500, 54, 25, 86, 30, 35) > base
    assert cobb_douglas(27500, 54, 20, 120, 30, 35) > base
    assert cobb_douglas(27500, 54, 20, 86, 35, 35) > base


def test_m1_matches_bai1_central_forecast():
    df = baseline_forecast()
    assert df.nam.tolist() == list(range(2026, 2031))
    assert df.GDP.iloc[-1] == pytest.approx(18262, rel=0.01)   # Bài 1
    assert df.g.mean() == pytest.approx(0.0729, abs=0.002)


# ------------------------------- MCDM (M2) ----------------------------------
def test_topsis_scores_in_unit_interval_and_dominance():
    X = np.array([[10, 5], [8, 4], [12, 6]], float)   # hàng 3 trội tuyệt đối
    w = np.array([0.5, 0.5])
    C, _, _ = topsis(X, w, np.array([True, True]))
    assert ((C >= 0) & (C <= 1)).all()
    assert C.argmax() == 2 and C.argmin() == 1


def test_entropy_weights_sum_to_one():
    X = np.random.default_rng(0).uniform(1, 9, size=(6, 5))
    w = entropy_weights(X)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()


def test_m2_top_region_is_southeast():
    assert readiness_ranking().iloc[0]["vung"] == "Đông Nam Bộ"


# ------------------------------- LP Bài 2 -----------------------------------
def test_bai2_lp_optimum():
    """Khôi phục LP Bài 2 và kiểm tra Z* = 112,25 (đối chiếu báo cáo)."""
    import pulp
    c = [0.85, 1.20, 0.95, 1.35]
    m = pulp.LpProblem("bai2", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i+1}", lowBound=0) for i in range(4)]
    m += pulp.lpSum(ci * xi for ci, xi in zip(c, x))
    m += pulp.lpSum(x) <= 100
    m += x[0] >= 25
    m += x[1] >= 15
    m += x[2] >= 20
    m += x[3] >= 10
    m += x[1] + x[3] >= 0.35 * pulp.lpSum(x)
    m.solve(pulp.PULP_CBC_CMD(msg=False))
    assert pulp.value(m.objective) == pytest.approx(112.25, abs=1e-6)


# ------------------------------- M3 -----------------------------------------
def test_m3_respects_budget_and_equity():
    X, Z, st = allocate(budget=50000, lam=0.68)
    assert st == "Optimal" and Z == pytest.approx(54192, rel=0.01)
    assert X.sum() <= 50000 + 1e-6
    D_after = np.array([38, 78, 55, 32, 82, 48]) + 0.002 * X[:, 1]
    assert D_after.min() >= 0.68 * D_after.max() - 1e-6


def test_m3_lam_070_infeasible():
    _, _, st = allocate(budget=50000, lam=0.70)
    assert st != "Optimal"          # bài học Bài 4


# ------------------------------- M4 -----------------------------------------
def test_m4_netjob_positive_and_h_mix_creates_more_jobs():
    nj_ai, *_ = netjob_for_mix(0.45, 0.15)   # thiên AI
    nj_h, *_ = netjob_for_mix(0.10, 0.40)    # thiên đào tạo lại
    assert nj_ai > 0 and nj_h > nj_ai


def test_m4_markov_rows_are_distributions():
    P = markov_projection(0.3, 0.3)
    assert np.allclose(P.sum(axis=1), 1.0) and (P >= -1e-9).all()


# --------------------------- engine + M5 ------------------------------------
def test_engine_budget_accumulation_is_exact():
    tr = simulate(np.array([0.25, 0.25, 0.25, 0.25]), horizon=2)
    assert tr.K.iloc[-1] == pytest.approx(27500 + 2 * 250)
    assert tr.AI.iloc[-1] == pytest.approx(86 + 2 * 250 / 20)


def test_scenarios_sum_to_one():
    for s in SCENARIOS.values():
        assert s.sum() == pytest.approx(1.0)


def test_s5_beats_all_fixed_scenarios():
    s5, sc5 = optimize_s5()
    assert sc5 >= max(composite_score(simulate(s)) for s in SCENARIOS.values()) - 1e-6


def test_m5_var_below_mean():
    m = risk_assessment(SCENARIOS["S3 AI dẫn dắt"], n_sims=80)
    assert m["gdp_var5"] < m["gdp_mean"]
    assert 0 <= m["dependency"] <= 1

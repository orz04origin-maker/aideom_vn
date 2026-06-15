# -*- coding: utf-8 -*-
"""ENGINE — Bộ mô phỏng kịch bản tích hợp AIDEOM-VN (Bài 12).

Tích hợp M1 (động học sản xuất Bài 1/8), M4 (lao động Bài 9) và M5 (rủi ro)
trên cùng một quỹ đạo 2026-2030. Động học đồng nhất với môi trường RL Bài 11
(tích lũy thuần từ ngân sách công B = 1.000 nghìn tỷ/năm; TFP nền 3%/năm
cộng phần nội sinh theo D, AI, H) nhưng TẤT ĐỊNH (tắt nhiễu) để so sánh
kịch bản công bằng; phần ngẫu nhiên được M5 xử lý riêng bằng Monte-Carlo.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from production import cobb_douglas, PHI1, PHI2, PHI3
from rl_env import BUDGET, L_CONST, G_A0, INIT

HORIZON = 5            # 2026-2030
SCENARIOS = {
    "S1 Truyền thống":  np.array([0.70, 0.10, 0.10, 0.10]),
    "S2 Số hóa nhanh":  np.array([0.25, 0.45, 0.15, 0.15]),
    "S3 AI dẫn dắt":    np.array([0.20, 0.20, 0.45, 0.15]),
    "S4 Bao trùm số":   np.array([0.30, 0.20, 0.10, 0.40]),
}


def simulate(shares, horizon: int = HORIZON, noise: float = 0.0,
             rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Mô phỏng quỹ đạo K, D, AI, H, GDP, u, cyber với cơ cấu chi `shares`
    (s_K, s_D, s_AI, s_H) cố định mỗi năm. noise>0 bật nhiễu cầu log-chuẩn."""
    s = np.asarray(shares, float)
    assert abs(s.sum() - 1.0) < 1e-6 and (s >= 0).all()
    if rng is None:
        rng = np.random.default_rng(0)
    K, D, AI, H = INIT["K"], INIT["D"], INIT["AI"], INIT["H"]
    A, u = INIT["A"], INIT["u"]
    Y = cobb_douglas(K, L_CONST, D, AI, H, A)
    rows = []
    for t in range(horizon):
        K += s[0] * BUDGET
        D += s[1] * BUDGET / 100.0
        AI += s[2] * BUDGET / 20.0
        H += s[3] * BUDGET / 200.0
        A *= 1.0 + G_A0 + PHI1 * D / 100 + PHI2 * AI / 100 + PHI3 * H / 100
        Y_new = cobb_douglas(K, L_CONST, D, AI, H, A)
        if noise > 0:
            Y_new *= float(np.exp(rng.normal(0.0, noise)))
        g = Y_new / Y - 1.0
        Y = Y_new
        u = float(np.clip(u + 0.8 * (s[2] - 0.9 * s[3]) + 0.3 * (0.065 - g),
                          1.5, 6.0))
        cyber = float(np.clip(0.5 * AI / 100 - 0.6 * H / 100, 0.0, 2.0))
        rows.append(dict(nam=2026 + t, GDP=Y, g=g, K=K, D=D, AI=AI, H=H,
                         u=u, cyber=cyber,
                         emis_flow=0.5 * s[0] + 0.35 * s[2]))
    return pd.DataFrame(rows)


def composite_score(traj: pd.DataFrame) -> float:
    """Điểm tổng hợp 0-1 để xếp hạng kịch bản và tối ưu S5:
    0,40·GDP + 0,25·việc làm (u thấp) + 0,20·an toàn mạng + 0,15·nhân lực."""
    last = traj.iloc[-1]
    # Chuẩn hóa GDP trên cửa sổ biến thiên thực tế giữa các kịch bản
    # (16.500-18.500 nghìn tỷ) để mục tiêu tăng trưởng đủ "độ dốc" so với
    # các mục tiêu xã hội — tránh nghiệm góc dồn hết vào H.
    gdp_n = float(np.clip((last.GDP - 16500.0) / 2000.0, 0, 1.2))
    u_n = float((6.0 - last.u) / 4.5)
    cyb_n = float(1.0 - last.cyber / 2.0)
    h_n = float(np.clip(last.H / 45.0, 0, 1.2))
    return 0.40 * gdp_n + 0.25 * u_n + 0.20 * cyb_n + 0.15 * h_n


def optimize_s5(x0=None):
    """S5 Tối ưu cân bằng: max composite_score trên đơn hình tỷ trọng
    (SLSQP; mỗi hạng mục tối thiểu 5%, tối đa 70%)."""
    if x0 is None:
        x0 = np.array([0.30, 0.25, 0.20, 0.25])

    def neg(sv):
        sv = np.clip(sv, 0.0, None)
        sv = sv / sv.sum()
        return -composite_score(simulate(sv))

    res = minimize(neg, x0, method="SLSQP",
                   bounds=[(0.05, 0.60)] * 4,
                   constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1.0}],
                   options=dict(maxiter=300, ftol=1e-10))
    s = np.clip(res.x, 0, None)
    return s / s.sum(), -res.fun


def kpi_table() -> pd.DataFrame:
    """Bảng KPI 2030 cho 5 kịch bản — sản phẩm trung tâm của dashboard."""
    from m4_labor import netjob_for_mix
    from m5_risk import risk_assessment
    scen = dict(SCENARIOS)
    s5, _ = optimize_s5()
    scen["S5 Tối ưu cân bằng"] = s5
    rows = []
    for name, s in scen.items():
        tr = simulate(s)
        last = tr.iloc[-1]
        nj, *_ = netjob_for_mix(s[2], s[3])
        risk = risk_assessment(s)
        rows.append({
            "Kịch bản": name,
            "s (K/D/AI/H)": "/".join(f"{v:.0%}".replace("%", "") for v in s),
            "GDP 2030 (nghìn tỷ)": last.GDP,
            "CAGR (%)": ((last.GDP / 12847.6) ** (1 / HORIZON) - 1) * 100,
            "Digital D": last.D, "AI Index": last.AI, "H (%)": last.H,
            "u (%)": last.u, "Cyber": last.cyber,
            "Phát thải (tích lũy)": tr.emis_flow.sum(),
            "NetJob (triệu)": nj,
            "GDP VaR5% (nghìn tỷ)": risk["gdp_var5"],
            "Điểm tổng hợp": composite_score(tr),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(kpi_table().round(2).to_string(index=False))

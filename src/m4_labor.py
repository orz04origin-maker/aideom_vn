# -*- coding: utf-8 -*-
"""M4 — Mô phỏng tác động AI tới thị trường lao động (AIDEOM-VN).

Đầu vào : tỷ trọng s_AI, s_H của kịch bản (định hình cơ cấu chương trình
          quốc gia 30.000 tỷ về ứng dụng AI và đào tạo lại — Bài 9)
Đầu ra  : NetJob tối ưu theo ngành + quỹ đạo xích Markov E/D/R 5 năm
Kỹ thuật: LP CVXPY (Bài 9, biến thể trần hấp thụ) + xích Markov 3 trạng thái
          Employed → Displaced → Retraining → Employed.
"""
import numpy as np
import cvxpy as cp

SECTORS = ['Nông-Lâm-TS', 'CN chế biến CT', 'Xây dựng', 'Bán buôn-bán lẻ',
           'Tài chính-NH', 'Logistics-VT', 'CNTT-TT', 'Giáo dục-ĐT']
L_ = np.array([13.20, 11.50, 4.80, 7.80, 0.55, 1.95, 0.62, 2.15])  # triệu LĐ
RISK = np.array([18, 42, 25, 38, 52, 35, 28, 22]) / 100
A1 = np.array([8.5, 32.5, 12.8, 22.4, 45.8, 28.5, 62.5, 18.5])  # việc mới/tỷ x_AI
B1 = np.array([45, 28, 35, 32, 22, 30, 20, 55], float)          # việc nâng cấp/tỷ x_H
C1 = np.array([5.2, 62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5])  # mất việc tiềm năng/tỷ
D1 = np.array([50, 32, 42, 38, 26, 36, 24, 62], float)          # năng lực tái đào tạo/tỷ
PROG_BUDGET = 30000.0   # tỷ VND — chương trình lao động quốc gia (Bài 9)


def netjob_for_mix(s_ai: float, s_h: float, budget: float = PROG_BUDGET):
    """LP Bài 9 với cơ cấu chi AI:H bị khóa theo kịch bản; trả về
    (netjob_total triệu việc, xA, xH, net theo ngành)."""
    wA = s_ai / (s_ai + s_h)
    xA, xH = cp.Variable(8, nonneg=True), cp.Variable(8, nonneg=True)
    net = cp.multiply(A1, xA) + cp.multiply(B1, xH) - cp.multiply(C1 * RISK, xA)
    cons = [cp.sum(xA) == budget * wA, cp.sum(xH) == budget * (1 - wA),
            net >= 0,
            cp.multiply(C1 * RISK, xA) <= cp.multiply(D1, xH),
            xA + xH <= 1500 * L_]                       # trần hấp thụ thực tế
    prob = cp.Problem(cp.Maximize(cp.sum(net)), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return 0.0, np.zeros(8), np.zeros(8), np.zeros(8)
    return float(prob.value) / 1e6, xA.value, xH.value, net.value


def markov_projection(s_ai: float, s_h: float, years: int = 5):
    """Xích Markov 3 trạng thái (E, D, R), bước 1 năm.
    p_ED tăng theo cường độ AI; p_DR tăng theo cường độ đào tạo lại."""
    p_ed = float(np.clip(0.015 + 0.05 * s_ai, 0.0, 0.06))
    p_dr = float(np.clip(0.35 + 0.90 * s_h, 0.0, 0.85))
    p_re = 0.70
    P = np.array([[1 - p_ed, p_ed, 0.0],
                  [0.0, 1 - p_dr, p_dr],
                  [p_re, 0.10, 0.20 - 0.0]])
    P[2, 2] = 1 - P[2, 0] - P[2, 1]
    v = np.array([1.0, 0.0, 0.0])
    path = [v]
    for _ in range(years):
        v = v @ P
        path.append(v)
    return np.array(path)   # (years+1) × 3, tỷ lệ lực lượng lao động


if __name__ == "__main__":
    nj, xa, xh, _ = netjob_for_mix(0.45, 0.15)
    print(f"S3 mix 75/25: NetJob = {nj:.2f} triệu")
    print(markov_projection(0.45, 0.15).round(3))

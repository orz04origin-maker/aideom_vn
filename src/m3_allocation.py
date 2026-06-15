# -*- coding: utf-8 -*-
"""M3 — Tối ưu phân bổ ngân sách vùng × hạng mục (AIDEOM-VN).

Đầu vào : ma trận hiệu quả biên β (6 vùng × 4 hạng mục I/D/AI/H), ngân sách
Đầu ra  : ma trận phân bổ tối ưu, tổng lợi ích, trạng thái LP
Kỹ thuật: Bài 4 — quy hoạch tuyến tính PuLP với ràng buộc công bằng số
          D_r + γ·x_{r,D} ≥ λ·max_r' (D_r' + γ·x_{r',D}).
"""
import numpy as np
import pulp

from common import REGIONS_VI

ITEMS = ["Hạ tầng", "Số hóa", "AI", "Nhân lực"]
BETA = np.array([[1.15, 0.85, 0.55, 1.30],   # NMM (TD&MNPB)
                 [0.95, 1.25, 1.40, 1.05],   # RRD (ĐBSH)
                 [1.05, 0.95, 0.85, 1.15],   # NCC (BTB&DHMT)
                 [1.20, 0.75, 0.45, 1.35],   # CH  (Tây Nguyên)
                 [0.90, 1.30, 1.55, 1.00],   # SE  (ĐNB)
                 [1.10, 0.85, 0.65, 1.25]])  # MD  (ĐBSCL)
D0 = np.array([38, 78, 55, 32, 82, 48], float)
GAMMA = 0.002


def allocate(budget: float = 50000, lam: float = 0.68, floor: float = 5000,
             cap: float = 12000, h_min: float = 12000, with_equity: bool = True):
    """Giải LP phân bổ; trả về (X 6×4, Z, status)."""
    m = pulp.LpProblem("M3_allocation", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", (range(6), range(4)), lowBound=0)
    m += pulp.lpSum(BETA[r, j] * x[r][j] for r in range(6) for j in range(4))
    m += pulp.lpSum(x[r][j] for r in range(6) for j in range(4)) <= budget
    for r in range(6):
        m += pulp.lpSum(x[r][j] for j in range(4)) >= floor
        m += pulp.lpSum(x[r][j] for j in range(4)) <= cap
    m += pulp.lpSum(x[r][3] for r in range(6)) >= h_min
    if with_equity:
        M = pulp.LpVariable("Dmax")
        for r in range(6):
            m += D0[r] + GAMMA * x[r][1] <= M
            m += D0[r] + GAMMA * x[r][1] >= lam * M
    m.solve(pulp.PULP_CBC_CMD(msg=False))
    X = np.array([[x[r][j].value() or 0.0 for j in range(4)] for r in range(6)])
    return X, float(pulp.value(m.objective) or 0.0), pulp.LpStatus[m.status]


def allocation_table(X: np.ndarray):
    import pandas as pd
    df = pd.DataFrame(X, columns=ITEMS,
                      index=REGIONS_VI)
    df["Tổng"] = df.sum(axis=1)
    return df


if __name__ == "__main__":
    X, Z, st = allocate()
    print(f"Z* = {Z:,.0f} ({st})")
    print(allocation_table(X).round(0).to_string())

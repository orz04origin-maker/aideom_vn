# -*- coding: utf-8 -*-
"""M1 — Dự báo kinh tế vĩ mô 2026-2030 (AIDEOM-VN).

Đầu vào : data/vietnam_macro_2020_2025.csv
Đầu ra  : DataFrame GDP, TFP, lao động 2026-2030 theo kịch bản cơ sở
Kỹ thuật: Cobb-Douglas mở rộng hiệu chỉnh ở Bài 1; ngoại suy đầu vào
          K, D, AI, H theo CAGR lịch sử 2020-2025, L theo xu thế tuyến tính.
"""
import numpy as np
import pandas as pd

from production import cobb_douglas, tfp_from_data
from common import load_macro

# Chuỗi đầu vào 2020-2025 dùng hiệu chỉnh ở Bài 1 (nghìn tỷ VND, triệu LĐ, điểm chỉ số)
K_HIST = np.array([16500, 18200, 20100, 21800, 23800, 25900], float)
L_HIST = np.array([53.6, 52.9, 53.9, 54.5, 53.8, 53.4], float)
AI_HIST = np.array([55.6, 58.9, 62.4, 66.8, 73.5, 80.1], float)
H_HIST = np.array([24.1, 25.0, 25.9, 26.8, 28.0, 29.2], float)
ALPHA, BETA_L, GAMMA_D, DELTA_AI, THETA = 0.33, 0.42, 0.10, 0.08, 0.07


def baseline_forecast(horizon: int = 5) -> pd.DataFrame:
    """Dự báo cơ sở 2026-2030 — kịch bản trung tâm của Bài 1:
    D, AI, H đi tuyến tính tới mục tiêu 2030 (30; 100; 35), K và L tăng 6%/năm,
    TFP tăng 1,2%/năm (phần "thuần" sau khi đã tách đóng góp D/AI/H)."""
    macro = load_macro()
    D_hist = macro["digital_economy_share_GDP_pct"].to_numpy(float)
    Y_hist = macro["GDP_trillion_VND"].to_numpy(float)
    A_hist = tfp_from_data(Y_hist, K_HIST, L_HIST, D_hist, AI_HIST, H_HIST)

    D_t = np.linspace(D_hist[-1], 30.0, horizon + 1)[1:]
    AI_t = np.linspace(AI_HIST[-1], 100.0, horizon + 1)[1:]
    H_t = np.linspace(H_HIST[-1], 35.0, horizon + 1)[1:]

    rows, Y_prev = [], Y_hist[-1]
    K, L, A = K_HIST[-1], L_HIST[-1], A_hist[-1]
    for t in range(horizon):
        K, L, A = K * 1.06, L * 1.06, A * 1.012
        Y = cobb_douglas(K, L, D_t[t], AI_t[t], H_t[t], A)
        rows.append(dict(nam=2026 + t, GDP=Y, g=Y / Y_prev - 1, TFP=A, L=L,
                         K=K, D=D_t[t], AI=AI_t[t], H=H_t[t]))
        Y_prev = Y
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = baseline_forecast()
    print(df.round(2).to_string(index=False))

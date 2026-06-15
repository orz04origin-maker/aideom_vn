# -*- coding: utf-8 -*-
"""Hàm sản xuất Cobb-Douglas mở rộng và động học AIDEOM-VN (dùng chung)."""
import numpy as np

ALPHA, BETA, GAMMA, DELTA, THETA = 0.33, 0.42, 0.10, 0.08, 0.07
# Khấu hao & tham số động học (Bài 8)
DK, DD, DAI = 0.05, 0.12, 0.15
THETA_H, MU = 0.8, 0.02
PHI1, PHI2, PHI3 = 0.003, 0.002, 0.004
RHO = 0.97
# Hệ số quy đổi đầu tư -> đơn vị trạng thái (nghìn tỷ VND / 1 đơn vị),
# nhất quán với môi trường RL ở Bài 11 (D: 100, AI: 20, H: 200).
KAPPA_D, KAPPA_AI, KAPPA_H = 100.0, 20.0, 200.0


def cobb_douglas(K, L, D, AI, H, A=1.0):
    return A * K**ALPHA * L**BETA * D**GAMMA * AI**DELTA * H**THETA


def tfp_from_data(Y, K, L, D, AI, H):
    return Y / (K**ALPHA * L**BETA * D**GAMMA * AI**DELTA * H**THETA)


def step_states(K, D, AI, H, A, I_K, I_D, I_AI, I_H):
    """Một bước chuyển trạng thái (đầu tư I theo nghìn tỷ VND)."""
    K1 = (1 - DK) * K + I_K
    D1 = (1 - DD) * D + I_D / KAPPA_D
    AI1 = (1 - DAI) * AI + I_AI / KAPPA_AI
    H1 = H + THETA_H * I_H / KAPPA_H - MU * H
    # TFP nội sinh; D, AI, H chuẩn hóa về [0,1] để tránh bùng nổ phi thực tế
    A1 = A * (1 + PHI1 * D / 100 + PHI2 * AI / 100 + PHI3 * H / 100)
    return K1, D1, AI1, H1, A1

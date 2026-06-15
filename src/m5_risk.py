# -*- coding: utf-8 -*-
"""M5 — Đánh giá rủi ro kịch bản (AIDEOM-VN).

Đầu vào : tỷ trọng phân bổ kịch bản
Đầu ra  : bộ chỉ số rủi ro (an ninh mạng, môi trường, phụ thuộc công nghệ)
          + GDP-2030 VaR 5% theo Monte-Carlo nhiễu cầu (tinh thần Bài 7 & 10)
Kỹ thuật: mô phỏng N kịch bản nhiễu log-chuẩn σ=1,5%/năm trên engine;
          chỉ số phụ thuộc = mức độ chi AI không kèm năng lực nội địa (H).
"""
import numpy as np


def risk_assessment(shares, n_sims: int = 300, sigma: float = 0.015,
                    seed: int = 2026) -> dict:
    """Trả về dict: cyber (chỉ số cuối kỳ), emission (tích lũy),
    dependency (0-1), gdp_var5, gdp_mean, gdp_std."""
    from engine import simulate          # import muộn tránh vòng lặp
    s = np.asarray(shares, float)
    det = simulate(s)
    cyber = float(det.cyber.iloc[-1])
    emission = float(det.emis_flow.sum())
    dependency = float(np.clip(s[2] / (s[2] + s[3]), 0, 1))   # AI/(AI+H)
    rng = np.random.default_rng(seed)
    finals = np.array([simulate(s, noise=sigma, rng=rng).GDP.iloc[-1]
                       for _ in range(n_sims)])
    return dict(cyber=cyber, emission=emission, dependency=dependency,
                gdp_var5=float(np.quantile(finals, 0.05)),
                gdp_mean=float(finals.mean()), gdp_std=float(finals.std()))


def risk_flags(metrics: dict, u_final: float) -> list[str]:
    """Sinh cảnh báo định tính cho tab 'Cảnh báo rủi ro' của dashboard."""
    flags = []
    if metrics["cyber"] > 0.6:
        flags.append("⚠️ An ninh mạng: AI Index vượt xa năng lực nhân lực — "
                     "tăng đầu tư H hoặc làm chậm nhịp AI.")
    if metrics["dependency"] > 0.7:
        flags.append("⚠️ Phụ thuộc công nghệ: >70% chi AI so với (AI+H) — "
                     "rủi ro nhập khẩu giải pháp, thiếu năng lực nội địa.")
    if metrics["emission"] > 2.2:
        flags.append("⚠️ Môi trường: cường độ phát thải tích lũy cao "
                     "(thiên về vốn vật chất / hạ tầng AI tiêu thụ điện).")
    if u_final > 3.2:
        flags.append("⚠️ Việc làm: thất nghiệp cuối kỳ vượt 3,2% — "
                     "cần gói đào tạo lại (tăng s_H).")
    if not flags:
        flags.append("✅ Không có cảnh báo vượt ngưỡng ở kịch bản này.")
    return flags

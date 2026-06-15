# -*- coding: utf-8 -*-
"""Bài 12 — Chạy nguyên mẫu AIDEOM-VN: bảng KPI 5 kịch bản + hình minh họa."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from engine import SCENARIOS, simulate, optimize_s5, kpi_table, composite_score
from m2_readiness import readiness_ranking
from m3_allocation import allocate, allocation_table
from m5_risk import risk_assessment, risk_flags
from common import save_summary, savefig

pd.set_option('display.width', 250)
out = []

# ---------- M2: bản đồ sẵn sàng số ----------
r2 = readiness_ranking()
out.append("[M2] XẾP HẠNG SẴN SÀNG SỐ & AI 6 VÙNG (TOPSIS – trọng số entropy):")
out.append(r2.round(4).to_string(index=False))

# ---------- M3: phân bổ tối ưu tham chiếu ----------
X3, Z3, st3 = allocate(budget=50000, lam=0.68)
out.append(f"\n[M3] PHÂN BỔ LP 50.000 tỷ (λ=0,68): Z* = {Z3:,.0f} điểm lợi ích ({st3})")
out.append(allocation_table(X3).round(0).to_string())

# ---------- KPI 5 kịch bản ----------
s5, sc5 = optimize_s5()
kpi = kpi_table()
out.append(f"\n[S5] Cơ cấu tối ưu cân bằng (SLSQP, ràng buộc 5–60%/hạng mục): "
           f"K={s5[0]:.0%}, D={s5[1]:.0%}, AI={s5[2]:.0%}, H={s5[3]:.0%} "
           f"— điểm tổng hợp {sc5:.3f}")
out.append("\n[KPI] BẢNG TỔNG HỢP 2030 — 5 KỊCH BẢN CHÍNH SÁCH:")
out.append(kpi.round(2).to_string(index=False))
best = kpi.loc[kpi['Điểm tổng hợp'].idxmax(), 'Kịch bản']
out.append(f"  => Kịch bản dẫn đầu theo điểm tổng hợp: {best}.")

# ---------- M5: cảnh báo rủi ro từng kịch bản ----------
out.append("\n[M5] CẢNH BÁO RỦI RO THEO KỊCH BẢN:")
scen_all = dict(SCENARIOS); scen_all['S5 Tối ưu cân bằng'] = s5
for name, s in scen_all.items():
    tr = simulate(s)
    m = risk_assessment(s, n_sims=120)
    out.append(f"  {name} (dependency={m['dependency']:.2f}, "
               f"VaR5%={m['gdp_var5']:,.0f}):")
    for f in risk_flags(m, tr.u.iloc[-1]):
        out.append(f"    {f}")

# ---------- Hình 1: quỹ đạo GDP ----------
fig, ax = plt.subplots(figsize=(9.5, 5.2))
colors = ['#264653', '#2a9d8f', '#e76f51', '#f4a261', '#6a4c93']
for (name, s), c in zip(scen_all.items(), colors):
    tr = simulate(s)
    ax.plot([2025] + list(tr.nam), [12847.6] + list(tr.GDP), 'o-', color=c,
            lw=2, ms=4, label=name)
ax.set_xlabel('Năm'); ax.set_ylabel('GDP (nghìn tỷ VND, giá 2024)')
ax.set_title('Bài 12 — Quỹ đạo GDP 2026-2030 theo 5 kịch bản AIDEOM-VN')
ax.legend(fontsize=8); plt.tight_layout(); savefig('bai12_gdp_paths')

# ---------- Hình 2: radar KPI chuẩn hóa ----------
metrics = ['GDP 2030 (nghìn tỷ)', 'H (%)', 'NetJob (triệu)', 'u (%)',
           'Cyber', 'Phát thải (tích lũy)']
labels = ['GDP 2030', 'Nhân lực H', 'NetJob', 'Việc làm (u thấp)',
          'An toàn mạng', 'Môi trường']
M = kpi[metrics].to_numpy(float)
Mn = (M - M.min(0)) / (M.max(0) - M.min(0) + 1e-12)
Mn[:, 3:] = 1 - Mn[:, 3:]                       # u, cyber, phát thải: thấp = tốt
ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
fig = plt.figure(figsize=(7.2, 6.4))
ax = plt.subplot(polar=True)
for i, (name, c) in enumerate(zip(kpi['Kịch bản'], colors)):
    v = Mn[i].tolist()
    ax.plot(ang + ang[:1], v + v[:1], color=c, lw=1.8, label=name)
    ax.fill(ang + ang[:1], v + v[:1], color=c, alpha=0.06)
ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=8)
ax.set_yticks([0.25, 0.5, 0.75]); ax.set_yticklabels([])
ax.set_title('Bài 12 — Hồ sơ KPI chuẩn hóa của 5 kịch bản', pad=18)
ax.legend(loc='upper right', bbox_to_anchor=(1.32, 1.10), fontsize=7.5)
plt.tight_layout(); savefig('bai12_radar')

# ---------- Hình 3: điểm tổng hợp + đánh đổi ----------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
axL.barh(kpi['Kịch bản'], kpi['Điểm tổng hợp'], color=colors)
axL.set_xlabel('Điểm tổng hợp (0,40 GDP + 0,25 việc làm + 0,20 an toàn mạng + 0,15 H)')
axL.set_title('Xếp hạng kịch bản theo điểm tổng hợp')
for i, v in enumerate(kpi['Điểm tổng hợp']):
    axL.text(v + 0.005, i, f'{v:.2f}', va='center', fontsize=9)
axR.scatter(kpi['GDP 2030 (nghìn tỷ)'], kpi['u (%)'],
            s=kpi['NetJob (triệu)'] * 220, c=colors, alpha=0.85)
for _, row in kpi.iterrows():
    axR.annotate(row['Kịch bản'].split()[0],
                 (row['GDP 2030 (nghìn tỷ)'], row['u (%)']),
                 textcoords='offset points', xytext=(6, 5), fontsize=8)
axR.set_xlabel('GDP 2030 (nghìn tỷ)'); axR.set_ylabel('Thất nghiệp cuối kỳ (%)')
axR.set_title('Đánh đổi tăng trưởng – việc làm (cỡ điểm = NetJob)')
plt.tight_layout(); savefig('bai12_tradeoff')

save_summary('bai12_summary', "\n".join(out))
print('BÀI 12 — HOÀN TẤT')

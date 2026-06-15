# -*- coding: utf-8 -*-
"""Bài 9 — Tác động AI tới thị trường lao động: tối đa hóa NetJob (CVXPY LP)."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import cvxpy as cp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import save_summary, savefig

NAMES = ['Nông-Lâm-TS', 'CN chế biến CT', 'Xây dựng', 'Bán buôn-bán lẻ',
         'Tài chính-NH', 'Logistics-VT', 'CNTT-TT', 'Giáo dục-ĐT']
L_   = np.array([13.20, 11.50, 4.80, 7.80, 0.55, 1.95, 0.62, 2.15])  # triệu LĐ
risk = np.array([18, 42, 25, 38, 52, 35, 28, 22]) / 100
a1 = np.array([8.5, 32.5, 12.8, 22.4, 45.8, 28.5, 62.5, 18.5])
b1 = np.array([45, 28, 35, 32, 22, 30, 20, 55], dtype=float)
c1 = np.array([5.2, 62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5])
d1 = np.array([50, 32, 42, 38, 26, 36, 24, 62], dtype=float)
BUDGET = 30000.0
out = []

def solve(absorb_cap=None, disp_cap=None):
    xA = cp.Variable(8, nonneg=True)
    xH = cp.Variable(8, nonneg=True)
    New = cp.multiply(a1, xA)
    Up  = cp.multiply(b1, xH)
    Disp = cp.multiply(c1 * risk, xA)
    Cap  = cp.multiply(d1, xH)
    Net = New + Up - Disp
    cons = [cp.sum(xA + xH) <= BUDGET, Net >= 0, Disp <= Cap]
    if absorb_cap is not None:
        cons.append(xA + xH <= absorb_cap)
    if disp_cap is not None:
        cons.append(Disp <= disp_cap)
    prob = cp.Problem(cp.Maximize(cp.sum(Net)), cons)
    prob.solve(solver=cp.CLARABEL)
    return prob, xA.value, xH.value, Net.value, Disp.value

# 9.4.1 — bài toán gốc (LP thuần): nghiệm góc
p0, xA0, xH0, Net0, Disp0 = solve()
out.append("[9.4.1] BÀI TOÁN GỐC — LP nghiệm góc")
out.append(f"  Trạng thái {p0.status}; Tổng NetJob = {p0.value:,.0f} việc làm = {p0.value/1e6:.2f} triệu")
out.append("  Ngành              x_AI (tỷ)   x_H (tỷ)   NetJob (nghìn việc)")
for i in range(8):
    out.append(f"  {NAMES[i]:<18s} {xA0[i]:>9,.0f}  {xH0[i]:>9,.0f}   {Net0[i]/1000:>10,.1f}")
out.append("  Nhận xét: LP dồn TOÀN BỘ 30.000 tỷ vào x_H ngành Giáo dục-ĐT (b1=55 việc/tỷ cao nhất)"
           "\n  — nghiệm góc kinh điển, đúng về toán nhưng phi thực tế về năng lực hấp thụ.")

# Biến thể có trần hấp thụ: mỗi ngành nhận tối đa 1.500 tỷ / 1 triệu lao động
cap = 1500 * L_
p1, xA1, xH1, Net1, Disp1 = solve(absorb_cap=cap)
out.append("\n[9.4.1b] BIẾN THỂ CÓ TRẦN HẤP THỤ x_AI+x_H ≤ 1.500 tỷ × L_i (thực tế hơn)")
out.append(f"  Tổng NetJob = {p1.value:,.0f} việc = {p1.value/1e6:.2f} triệu")
out.append("  Ngành              x_AI (tỷ)   x_H (tỷ)   NetJob (nghìn)  Displaced (nghìn)")
for i in range(8):
    out.append(f"  {NAMES[i]:<18s} {xA1[i]:>9,.0f}  {xH1[i]:>9,.0f}   {Net1[i]/1000:>9,.1f}     {Disp1[i]/1000:>9,.1f}")

# 9.4.2 — ngưỡng x_H tối thiểu cho CN chế biến chế tạo (i=1)
i = 1
ratio_cap = c1[i]*risk[i]/d1[i]
out.append(f"\n[9.4.2] NGƯỠNG ĐÀO TẠO LẠI TỐI THIỂU — CN CHẾ BIẾN CHẾ TẠO"
           f"\n  NetJob2 = (a1 − c1·risk)·x_AI + b1·x_H = ({a1[i]} − {c1[i]}×{risk[i]:.2f})·x_AI + {b1[i]}·x_H"
           f"\n          = {a1[i] - c1[i]*risk[i]:+.2f}·x_AI + {b1[i]}·x_H ≥ 0 với MỌI x_AI, x_H ≥ 0"
           f"\n  => Việc làm ròng của ngành 2 LUÔN dương (hệ số tạo việc 32,5 > hệ số mất 26,2)."
           f"\n  Ràng buộc THỰC SỰ trói buộc là năng lực đào tạo lại: Displaced ≤ RetrainCap"
           f"\n  ⟺ {c1[i]}×{risk[i]:.2f}·x_AI ≤ {d1[i]}·x_H ⟺ x_H ≥ {ratio_cap:.3f}·x_AI."
           f"\n  Ví dụ x_AI = 5.000 tỷ thì cần x_H ≥ {ratio_cap*5000:,.0f} tỷ cho riêng ngành này."
           f"\n  Đây chính là 'tốc độ tự động hóa không vượt quá năng lực đào tạo lại' (Mục 10).")

# 9.4.4 — thêm trần mất việc 5% lao động ngành
disp_cap = 0.05 * L_ * 1e6
p2, xA2, xH2, Net2, Disp2 = solve(absorb_cap=cap, disp_cap=disp_cap)
out.append(f"\n[9.4.4] THÊM RÀNG BUỘC Displaced_i ≤ 5%·L_i: trạng thái {p2.status}"
           f"\n  Tổng NetJob = {p2.value:,.0f} ({(p2.value-p1.value):+,.0f} so với 9.4.1b)"
           f"\n  Ràng buộc 5% tương đương trần x_AI: CN chế biến {0.05*L_[1]*1e6/(c1[1]*risk[1]):,.0f} tỷ;"
           f" Tài chính-NH {0.05*L_[4]*1e6/(c1[4]*risk[4]):,.0f} tỷ —"
           f"\n  với ngân sách 30.000 tỷ thì các trần này KHÔNG trói buộc => bài toán vẫn khả thi, nghiệm không đổi đáng kể.")

# 9.4.3 — Sankey dịch chuyển lao động nhóm dễ tổn thương (ngành 1, 3, 4) theo nghiệm 9.4.1b
fig = plt.figure(figsize=(11, 6.5))
ax = fig.add_subplot(111)
vuln = [0, 2, 3]
y0 = 0
colors = ['#e76f51', '#f4a261', '#e9c46a']
for k, i in enumerate(vuln):
    new_k  = a1[i]*xA1[i]/1000
    up_k   = b1[i]*xH1[i]/1000
    disp_k = c1[i]*risk[i]*xA1[i]/1000
    net_k  = Net1[i]/1000
    ax.barh(y0, -disp_k, height=0.55, color='#9d0208', alpha=0.85)
    ax.barh(y0,  new_k, height=0.55, left=0, color=colors[k], alpha=0.95)
    ax.barh(y0,  up_k, height=0.55, left=new_k, color='#2a9d8f', alpha=0.95)
    ax.text(-disp_k - 12, y0, f'-{disp_k:,.0f}', ha='right', va='center', fontsize=9)
    ax.text(new_k + up_k + 12, y0, f'ròng +{net_k:,.0f}', ha='left', va='center', fontsize=9, weight='bold')
    ax.text(-disp_k/2 if disp_k > 30 else -disp_k-5, y0+0.42, 'mất việc do TĐH',
            fontsize=7, ha='center', color='#9d0208')
    ax.set_yticks(range(len(vuln)))
    y0 += 1
ax.set_yticks(range(len(vuln)))
ax.set_yticklabels([NAMES[i] for i in vuln])
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel('Nghìn việc làm (trái: dịch chuyển/mất; phải: việc mới AI + nâng cấp kỹ năng)')
ax.set_title('Bài 9 — Luồng dịch chuyển lao động nhóm dễ tổn thương (nghiệm có trần hấp thụ)')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#9d0208', label='Mất việc (Displaced)'),
                   Patch(color='#e76f51', label='Việc mới từ AI (NewJob)'),
                   Patch(color='#2a9d8f', label='Nâng cấp kỹ năng (UpgradeJob)')], loc='lower right')
plt.tight_layout(); savefig('bai09_sankey')

# Hình 2: phân bổ và NetJob theo ngành
fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
xp = np.arange(8)
axL.bar(xp - 0.2, xA1, 0.4, label='x_AI', color='#e76f51')
axL.bar(xp + 0.2, xH1, 0.4, label='x_H', color='#2a9d8f')
axL.set_xticks(xp); axL.set_xticklabels(NAMES, rotation=35, ha='right', fontsize=8)
axL.set_ylabel('tỷ VND'); axL.legend(); axL.set_title('Phân bổ tối ưu (trần hấp thụ)')
axR.bar(xp, Net1/1000, color='#264653')
axR.set_xticks(xp); axR.set_xticklabels(NAMES, rotation=35, ha='right', fontsize=8)
axR.set_ylabel('NetJob (nghìn việc)'); axR.set_title('Việc làm ròng theo ngành')
plt.tight_layout(); savefig('bai09_allocation')

save_summary('bai09_summary', "\n".join(out))
print('BÀI 9 — HOÀN TẤT')

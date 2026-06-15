# -*- coding: utf-8 -*-
"""Bài 5 — MIP lựa chọn 15 dự án chuyển đổi số quốc gia 2026-2030 (PuLP + CBC)."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pulp import (LpProblem, LpMaximize, LpVariable, lpSum, value,
                  PULP_CBC_CMD, LpStatus)
from common import save_summary, savefig

P = list(range(1, 16))
TEN = {1:'TT dữ liệu QG Hòa Lạc', 2:'TT dữ liệu QG phía Nam', 3:'5G toàn quốc',
       4:'VNeID 2.0', 5:'Cổng DVC QG v3', 6:'Y tế số QG', 7:'Giáo dục số K-12',
       8:'TT AI QG + supercomputing', 9:'Sandbox fintech', 10:'Logistics thông minh',
       11:'Nông nghiệp số ĐBSCL', 12:'Đào tạo 50k kỹ sư AI/BD', 13:'Khu CN bán dẫn BN-BG',
       14:'An ninh mạng QG (SOC)', 15:'Open Data QG'}
C  = {1:12000,2:11500,3:18000,4:4500,5:3200,6:5800,7:6500,8:15000,
      9:2500,10:7200,11:4800,12:8500,13:20000,14:3800,15:1500}
C1 = {1:8500,2:7500,3:12000,4:3500,5:2500,6:4000,7:4500,8:9000,
      9:1800,10:5000,11:3500,12:5500,13:13000,14:2800,15:1200}
B  = {1:21500,2:20800,3:32500,4:9200,5:6800,6:11400,7:12200,8:28500,
      9:5800,10:13800,11:8500,12:16200,13:35000,14:7500,15:3800}
# Xác suất hoàn thành đúng tiến độ (câu 5.4.4)
p_done = {1:0.85,2:0.85,3:0.85,4:0.75,5:0.75,6:0.80,7:0.80,8:0.65,
          9:0.80,10:0.80,11:0.80,12:0.80,13:0.65,14:0.80,15:0.80}

def build(budget=80000, budget12=40000, force_p1p2=False, drop_excl=False,
          expected=False):
    m = LpProblem('VN_Project_Selection', LpMaximize)
    y = LpVariable.dicts('y', P, cat='Binary')
    if expected:
        m += lpSum(p_done[i]*B[i]*y[i] for i in P)
    else:
        m += lpSum(B[i]*y[i] for i in P)
    m += lpSum(C[i]*y[i] for i in P) <= budget, 'C1_ngansach5nam'
    m += lpSum(C1[i]*y[i] for i in P) <= budget12, 'C2_ngansach12'
    if not drop_excl:
        m += y[1] + y[2] <= 1, 'C3_loaitru_TTDL'
    m += y[8] <= y[12], 'C4_AI_can_daotao'
    m += y[13] <= y[12], 'C5_BD_can_daotao'
    m += y[4] + y[5] >= 1, 'C6a_chinhphuso'
    m += y[14] >= 1, 'C6b_anninh'
    m += lpSum(y[i] for i in P) >= 7, 'C7_min'
    m += lpSum(y[i] for i in P) <= 11, 'C7_max'
    if force_p1p2:
        m += y[1] >= 1; m += y[2] >= 1
    m.solve(PULP_CBC_CMD(msg=False))
    sel = [i for i in P if y[i].value() and y[i].value() > 0.5]
    return m, sel

def report(m, sel, expected=False):
    cost = sum(C[i] for i in sel); cost12 = sum(C1[i] for i in sel)
    ben = sum(B[i] for i in sel)
    eben = sum(p_done[i]*B[i] for i in sel)
    lines = [f"  Trạng thái: {LpStatus[m.status]}"]
    for i in sel:
        lines.append(f"   P{i:<2d} {TEN[i]:<28s} C={C[i]:>6,} B={B[i]:>6,} B/C={B[i]/C[i]:.2f}")
    lines.append(f"  Số dự án: {len(sel)}; Tổng chi phí = {cost:,} (năm1-2: {cost12:,}); "
                 f"Tổng lợi ích = {ben:,}; Z* = {value(m.objective):,.1f}")
    lines.append(f"  NPV biên Z*/chi phí = {value(m.objective)/cost:.3f}"
                 + (f"; E[B] = {eben:,.0f}" if expected else ""))
    return "\n".join(lines), cost, ben

out = []
# 5.4.1 — bài toán gốc
m0, sel0 = build()
txt, cost0, ben0 = report(m0, sel0)
out.append("[5.4.1] NGÂN SÁCH 80.000 TỶ — kết quả gốc\n" + txt)

# 5.4.2 — ngân sách 100.000
m1, sel1 = build(budget=100000, budget12=40000)
txt1, cost1, ben1 = report(m1, sel1)
add_ = sorted(set(sel1) - set(sel0)); rem_ = sorted(set(sel0) - set(sel1))
out.append("\n[5.4.2] NGÂN SÁCH 100.000 TỶ\n" + txt1 +
           f"\n  Thêm: {['P%d'%i for i in add_]}; Bỏ: {['P%d'%i for i in rem_]}"
           f"\n  Lưu ý: ràng buộc năm 1-2 (≤40.000 tỷ) trở thành nút thắt chính khi tổng ngân sách được nới.")

# 5.4.3 — Quốc hội yêu cầu cả P1 & P2
m2, sel2 = build(force_p1p2=True)
if LpStatus[m2.status] != 'Optimal':
    out.append("\n[5.4.3] BẮT BUỘC CẢ P1 VÀ P2: VÔ NGHIỆM với ràng buộc loại trừ C3 (y1+y2≤1)."
               "\n  Mâu thuẫn logic: C3 nói 'chỉ một trung tâm dữ liệu', Quốc hội nói 'cả hai'."
               "\n  => Phải GỠ C3 (thay đổi thiết kế chính sách) rồi giải lại:")
    m2b, sel2b = build(force_p1p2=True, drop_excl=True)
    txt2, cost2, ben2 = report(m2b, sel2b)
    out.append(txt2 + f"\n  So với gốc: Z* {ben0:,} -> {ben2:,} (Δ = {ben2-ben0:+,}); "
               f"redundancy 2 trung tâm dữ liệu chiếm {C[1]+C[2]:,} tỷ chi phí.")
else:
    txt2, cost2, ben2 = report(m2, sel2)
    out.append("\n[5.4.3] BẮT BUỘC CẢ P1 VÀ P2 (khả thi)\n" + txt2)

# 5.4.4 — kỳ vọng với xác suất hoàn thành
m3, sel3 = build(expected=True)
txt3, cost3, ben3 = report(m3, sel3, expected=True)
ch_add = sorted(set(sel3) - set(sel0)); ch_rem = sorted(set(sel0) - set(sel3))
out.append("\n[5.4.4] TỐI ĐA HÓA LỢI ÍCH KỲ VỌNG E[Z]=Σ p_i·B_i·y_i"
           f"\n  p: hạ tầng 0,85; chính phủ số 0,75; AI/bán dẫn 0,65; còn lại 0,80\n" + txt3 +
           f"\n  Thay đổi so với 5.4.1: thêm {['P%d'%i for i in ch_add]}, bỏ {['P%d'%i for i in ch_rem]}"
           "\n  Nhận xét: rủi ro tiến độ làm giảm sức hấp dẫn tương đối của các siêu dự án AI/bán dẫn (p=0,65).")

# Hình 1: B/C ratio và lựa chọn
fig, ax = plt.subplots(figsize=(10, 5.5))
ratio = {i: B[i]/C[i] for i in P}
order = sorted(P, key=lambda i: -ratio[i])
colors = ['#2a9d8f' if i in sel0 else '#bbbbbb' for i in order]
ax.bar([f'P{i}' for i in order], [ratio[i] for i in order], color=colors)
ax.set_ylabel('Tỷ suất lợi ích / chi phí (B/C)')
ax.set_title('Bài 5 — B/C của 15 dự án (xanh = được chọn, ngân sách 80.000 tỷ)')
ax.axhline(1.0, color='k', lw=0.6, ls='--')
plt.xticks(rotation=0); plt.tight_layout()
savefig('bai05_bc_ratio')

# Hình 2: so sánh danh mục giữa các phương án
scen = {'80k tỷ (gốc)': sel0, '100k tỷ': sel1,
        'P1+P2 (bỏ C3)': sel2b if LpStatus[m2.status] != 'Optimal' else sel2,
        'Kỳ vọng E[Z]': sel3}
M = np.zeros((len(scen), 15))
for k, (name, s) in enumerate(scen.items()):
    for i in s: M[k, i-1] = 1
fig, ax = plt.subplots(figsize=(11, 3.6))
im = ax.imshow(M, cmap='Greens', aspect='auto', vmin=0, vmax=1.3)
ax.set_xticks(range(15)); ax.set_xticklabels([f'P{i}' for i in P])
ax.set_yticks(range(len(scen))); ax.set_yticklabels(list(scen.keys()))
for k in range(len(scen)):
    for j in range(15):
        if M[k, j] > 0.5: ax.text(j, k, '✓', ha='center', va='center', color='white', fontsize=9)
ax.set_title('Bài 5 — Danh mục dự án được chọn theo từng phương án')
plt.tight_layout(); savefig('bai05_portfolio')

# Ghi chú P15
in15 = "ĐƯỢC chọn" if 15 in sel0 else "KHÔNG được chọn"
out.append(f"\n[Ghi chú 5.5a] P15 Open Data (B/C={B[15]/C[15]:.2f}, cao nhất danh mục) {in15} ở phương án gốc."
           "\n  Với knapsack có ràng buộc số lượng 7≤Σy≤11, dự án nhỏ B/C cao thường được giữ; nếu bị loại,"
           "\n  nguyên nhân là trần 11 dự án khiến mỗi 'suất' nên dành cho dự án có B tuyệt đối lớn.")

save_summary('bai05_summary', "\n".join(out))
print('BÀI 5 — HOÀN TẤT')

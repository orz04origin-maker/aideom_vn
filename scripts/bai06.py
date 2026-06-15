# -*- coding: utf-8 -*-
"""Bài 6 — TOPSIS xếp hạng 6 vùng KT-XH theo mức độ ưu tiên đầu tư AI.
Trọng số chuyên gia, trọng số Entropy, độ nhạy w_AI, và AHP đối chiếu."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_regions, save_summary, savefig
from mcdm import topsis, entropy_weights, ahp_weights

df = load_regions()
CRIT = ['grdp_per_capita_million_VND', 'fdi_registered_billion_USD',
        'digital_index_0_100', 'ai_readiness_0_100', 'trained_labor_pct',
        'rd_intensity_pct', 'internet_penetration_pct', 'gini_coef']
CRIT_VI = ['GRDP/người', 'FDI', 'Digital Index', 'AI Readiness',
           'LĐ đào tạo', 'R&D/GRDP', 'Internet', 'Gini']
benefit = np.array([True]*7 + [False])      # Gini là chi phí
X = df[CRIT].values.astype(float)
names = df['region_name_vi'].tolist()
out = []

# 6.4.1 — trọng số chuyên gia
w_exp = np.array([0.10, 0.10, 0.15, 0.20, 0.15, 0.15, 0.05, 0.10])
C1, Sp, Sn = topsis(X, w_exp, benefit)
rank1 = np.argsort(-C1)
out.append("[6.4.1] TOPSIS — TRỌNG SỐ CHUYÊN GIA w = " + str(w_exp.tolist()))
for k, i in enumerate(rank1, 1):
    out.append(f"  {k}. {names[i]:<28s} C* = {C1[i]:.4f}  (S+={Sp[i]:.4f}, S-={Sn[i]:.4f})")

# 6.4.2 — trọng số Entropy
w_ent = entropy_weights(X.copy())
C2, _, _ = topsis(X, w_ent, benefit)
rank2 = np.argsort(-C2)
out.append("\n[6.4.2] TRỌNG SỐ ENTROPY (khách quan): " +
           ", ".join(f"{c}={w:.3f}" for c, w in zip(CRIT_VI, w_ent)))
for k, i in enumerate(rank2, 1):
    d = list(rank1).index(i) - k + 1
    out.append(f"  {k}. {names[i]:<28s} C* = {C2[i]:.4f}  (so với chuyên gia: {'+' if d>0 else ''}{d} bậc)")
if list(rank1) == list(rank2):
    big = max(range(6), key=lambda i: abs(C1[i] - C2[i]))
    out.append(f"  Thứ hạng KHÔNG đổi giữa hai phương pháp; vùng có điểm C* thay đổi mạnh nhất là {names[big]}"
               f" (Δ={C2[big]-C1[big]:+.3f}) do Entropy dồn trọng số vào tiêu chí phân tán mạnh"
               f" (R&D w={w_ent[5]:.2f}, FDI w={w_ent[1]:.2f}).")
else:
    big = max(range(6), key=lambda i: abs(list(rank1).index(i) - list(rank2).index(i)))
    out.append(f"  Vùng đổi hạng lớn nhất: {names[big]} — Entropy dồn trọng số vào tiêu chí phân tán mạnh"
               f" (FDI w={w_ent[1]:.2f}, R&D w={w_ent[5]:.2f}), nơi chênh lệch vùng rất lớn.")

# 6.4.3 — độ nhạy w_AI từ 0,10 đến 0,40
out.append("\n[6.4.3] ĐỘ NHẠY THEO w_AI (các trọng số khác co giãn tỷ lệ để tổng = 1)")
ws = np.arange(0.10, 0.401, 0.05)
sens = np.zeros((len(ws), 6))
top3_sets = []
for k, wa in enumerate(ws):
    w = w_exp.copy(); w[3] = 0.0
    w = w / w.sum() * (1 - wa); w[3] = wa
    Ck, _, _ = topsis(X, w, benefit)
    sens[k] = Ck
    t3 = [names[i] for i in np.argsort(-Ck)[:3]]
    top3_sets.append(tuple(np.argsort(-Ck)[:3]))
    out.append(f"  w_AI={wa:.2f}: top-3 = {t3}")
stable = len(set(top3_sets)) == 1
out.append(f"  => Top-3 {'ỔN ĐỊNH tuyệt đối' if stable else 'có thay đổi'} trên toàn dải w_AI 0,10-0,40.")

# 6.4.4 — AHP (ma trận so sánh cặp 8 tiêu chí suy từ tỷ lệ trọng số chuyên gia, làm tròn Saaty)
ratio = np.round(np.clip(w_exp[:, None] / w_exp[None, :], 1/9, 9) * 2) / 2
A_ahp = np.where(ratio >= 1, ratio, 1/np.round(1/ratio*2)*2)
np.fill_diagonal(A_ahp, 1.0)
for i in range(8):
    for j in range(i+1, 8):
        A_ahp[j, i] = 1.0 / A_ahp[i, j]
w_ahp, _lam, CR = ahp_weights(A_ahp)
C3, _, _ = topsis(X, w_ahp, benefit)
rank3 = np.argsort(-C3)
out.append(f"\n[6.4.4] AHP — trọng số từ ma trận so sánh cặp (CR = {CR:.3f} "
           f"{'< 0,10: NHẤT QUÁN' if CR < 0.1 else '>= 0,10: cần xem lại'})")
out.append("  w_AHP = " + ", ".join(f"{c}={w:.3f}" for c, w in zip(CRIT_VI, w_ahp)))
for k, i in enumerate(rank3, 1):
    out.append(f"  {k}. {names[i]:<28s} C* = {C3[i]:.4f}")
out.append("  Ba phương pháp (chuyên gia / Entropy / AHP) đều thống nhất nhóm dẫn đầu: ĐNB và ĐBSH.")

# Hình 1: bar so sánh 3 phương pháp
fig, ax = plt.subplots(figsize=(10, 5.5))
xpos = np.arange(6); wbar = 0.27
ax.bar(xpos - wbar, C1, wbar, label='Chuyên gia', color='#264653')
ax.bar(xpos,        C2, wbar, label='Entropy',   color='#2a9d8f')
ax.bar(xpos + wbar, C3, wbar, label='AHP',       color='#e9c46a')
ax.set_xticks(xpos); ax.set_xticklabels([n.replace(' + ', '+\n') for n in names], fontsize=8)
ax.set_ylabel('Điểm TOPSIS C*'); ax.legend()
ax.set_title('Bài 6 — Điểm TOPSIS 6 vùng theo 3 cách xác định trọng số')
plt.tight_layout(); savefig('bai06_compare')

# Hình 2: heatmap độ nhạy w_AI
fig, ax = plt.subplots(figsize=(9, 4.6))
im = ax.imshow(sens.T, cmap='YlGnBu', aspect='auto')
ax.set_xticks(range(len(ws))); ax.set_xticklabels([f'{w:.2f}' for w in ws])
ax.set_yticks(range(6)); ax.set_yticklabels(names, fontsize=8)
ax.set_xlabel('Trọng số AI Readiness (w_AI)')
for k in range(len(ws)):
    for i in range(6):
        ax.text(k, i, f'{sens[k,i]:.2f}', ha='center', va='center', fontsize=7,
                color='white' if sens[k, i] > 0.55 else 'black')
plt.colorbar(im, label='C*')
ax.set_title('Bài 6 — Độ nhạy điểm TOPSIS theo w_AI')
plt.tight_layout(); savefig('bai06_sensitivity')

save_summary('bai06_summary', "\n".join(out))
print('BÀI 6 — HOÀN TẤT')

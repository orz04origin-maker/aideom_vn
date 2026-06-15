# -*- coding: utf-8 -*-
"""Bài 7 — Tối ưu đa mục tiêu Pareto (NSGA-II, pymoo): tăng trưởng, bao trùm,
phát thải, an ninh dữ liệu trên 24 biến phân bổ vùng × hạng mục."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from common import save_summary, savefig, REGIONS_VI
from mcdm import topsis

BETA = np.array([[1.15, 0.85, 0.55, 1.30],
                 [0.95, 1.25, 1.40, 1.05],
                 [1.05, 0.95, 0.85, 1.15],
                 [1.20, 0.75, 0.45, 1.35],
                 [0.90, 1.30, 1.55, 1.00],
                 [1.10, 0.85, 0.65, 1.25]])     # hàng: vùng; cột: I, D, AI, H
E   = np.array([0.42, 0.55, 0.48, 0.32, 0.62, 0.38])
RHO = np.array([0.18, 0.45, 0.28, 0.12, 0.52, 0.22])
SIG = np.array([0.32, 0.28, 0.30, 0.35, 0.25, 0.30])
D0  = np.array([38, 78, 55, 32, 82, 48], dtype=float)
GAMMA, LAM = 0.002, 0.68     # nhất quán với Bài 4 (λ=0,70 vô nghiệm)

class VietnamDigitalProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=24, n_obj=4, n_ieq_constr=20,
                         xl=np.zeros(24), xu=np.full(24, 12000.0))

    def _evaluate(self, x, out, *args, **kwargs):
        X = x.reshape(6, 4)
        f1 = -(BETA * X).sum()                                # max GDP gain
        sums = X.sum(axis=1)
        f2 = np.abs(sums - sums.mean()).mean()                # MAD ~ Gini xấp xỉ
        f3 = (E * (X[:, 0] + X[:, 2])).sum()                  # phát thải
        f4 = (RHO * X[:, 2]).sum() - (SIG * X[:, 3]).sum()    # rủi ro ròng
        out['F'] = [f1, f2, f3, f4]
        Dnew = D0 + GAMMA * X[:, 1]
        g = [sums.sum() - 50000.0]                            # C1
        g += list(5000.0 - sums)                              # C2 sàn vùng
        g += list(sums - 12000.0)                             # C3 trần vùng
        g += [12000.0 - X[:, 3].sum()]                        # C4 sàn H
        g += list(LAM * Dnew.max() - Dnew)                    # C5 công bằng số
        out['G'] = g

prob = VietnamDigitalProblem()
res = minimize(prob, NSGA2(pop_size=100), ('n_gen', 200), seed=42, verbose=False)
F, Xs = res.F, res.X
gdp, mad, emis, risk = -F[:, 0], F[:, 1], F[:, 2], F[:, 3]
out = [f"[7.4.1] NSGA-II pop=100, gen=200, seed=42 -> {len(F)} nghiệm Pareto khả thi",
       f"  GDP gain : {gdp.min():,.0f} – {gdp.max():,.0f} tỷ VND",
       f"  MAD vùng : {mad.min():,.0f} – {mad.max():,.0f} tỷ",
       f"  Phát thải: {emis.min():,.0f} – {emis.max():,.0f} (đv CO2 quy ước)",
       f"  Rủi ro   : {risk.min():,.0f} – {risk.max():,.0f}"]

# 7.4.3 — TOPSIS chọn nghiệm thỏa hiệp; ma trận [GDP(+), MAD(−), Emis(−), Risk(−)]
M = np.column_stack([gdp, mad, emis, risk])
wT = np.array([0.40, 0.25, 0.20, 0.15])
CT, _, _ = topsis(M, wT, np.array([True, False, False, False]))
i_comp = int(np.argmax(CT))
i_gdp  = int(np.argmax(gdp))
i_fair = int(np.argmin(mad))

def describe(idx, label):
    Xb = Xs[idx].reshape(6, 4)
    s = [f"  {label}: GDP={gdp[idx]:,.0f}; MAD={mad[idx]:,.0f}; Emis={emis[idx]:,.0f}; Risk={risk[idx]:,.0f}"]
    s.append("    Phân bổ (I/D/AI/H, tỷ): " + "; ".join(
        f"{REGIONS_VI[r][:12]} {Xb[r,0]:,.0f}/{Xb[r,1]:,.0f}/{Xb[r,2]:,.0f}/{Xb[r,3]:,.0f}"
        for r in range(6)))
    return "\n".join(s)

out.append("\n[7.4.3] NGHIỆM THỎA HIỆP THEO TOPSIS (w = 0,40/0,25/0,20/0,15)")
out.append(describe(i_comp, "Thỏa hiệp TOPSIS"))
out.append("")
out.append(describe(i_gdp, "Tăng trưởng cao nhất"))
out.append(describe(i_fair, "Công bằng nhất (MAD min)"))

# 7.4.4 — chi phí cơ hội
d_gdp  = (gdp[i_gdp] - gdp[i_comp]) / gdp[i_comp] * 100
d_mad  = (mad[i_gdp] - mad[i_comp]) / max(mad[i_comp], 1e-9) * 100
d_emis = (emis[i_gdp] - emis[i_comp]) / emis[i_comp] * 100
d_risk = risk[i_gdp] - risk[i_comp]
out.append(f"\n[7.4.4] CHI PHÍ CƠ HỘI: nghiệm tăng-trưởng-tối-đa so với nghiệm thỏa hiệp:"
           f"\n  GDP +{d_gdp:.1f}% nhưng MAD (bất bình đẳng) {d_mad:+.1f}%, phát thải {d_emis:+.1f}%,"
           f" rủi ro an ninh {d_risk:+,.0f} điểm."
           f"\n  => Tăng trưởng thêm phải 'mua' bằng tập trung vốn vào ĐNB/ĐBSH (AI hệ số 1,55/1,40)"
           f" — đúng cơ chế đánh đổi tăng trưởng – bao trùm – môi trường của Mục 8.2.")

# Hình 1: scatter 3D f1-f2-f3 tô màu theo f4
fig = plt.figure(figsize=(8.5, 6.5))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(gdp/1000, mad/1000, emis/1000, c=risk, cmap='coolwarm', s=18)
ax.scatter(gdp[i_comp]/1000, mad[i_comp]/1000, emis[i_comp]/1000,
           color='lime', s=140, marker='*', label='Thỏa hiệp TOPSIS')
ax.scatter(gdp[i_gdp]/1000, mad[i_gdp]/1000, emis[i_gdp]/1000,
           color='black', s=90, marker='^', label='Max GDP')
ax.set_xlabel('GDP gain (nghìn tỷ)'); ax.set_ylabel('MAD vùng (nghìn tỷ)')
ax.set_zlabel('Phát thải (nghìn đv)')
fig.colorbar(sc, label='Rủi ro an ninh ròng', shrink=0.6)
ax.legend(); ax.set_title('Bài 7 — Biên Pareto NSGA-II (f1, f2, f3; màu = f4)')
plt.tight_layout(); savefig('bai07_pareto3d')

# Hình 2: parallel coordinates 4 mục tiêu (chuẩn hóa 0-1)
Mn = (M - M.min(axis=0)) / (M.max(axis=0) - M.min(axis=0) + 1e-12)
Mn[:, 0] = 1 - Mn[:, 0]   # đảo GDP để mọi trục đều 'thấp = tốt'
fig, ax = plt.subplots(figsize=(9.5, 5.2))
for k in range(len(Mn)):
    ax.plot(range(4), Mn[k], color='steelblue', alpha=0.25, lw=0.8)
ax.plot(range(4), Mn[i_comp], color='red', lw=2.4, label='Thỏa hiệp TOPSIS')
ax.plot(range(4), Mn[i_gdp], color='black', lw=2.0, ls='--', label='Max GDP')
ax.set_xticks(range(4))
ax.set_xticklabels(['1−GDP gain\n(thấp=GDP cao)', 'MAD vùng', 'Phát thải', 'Rủi ro AN'])
ax.set_ylabel('Giá trị chuẩn hóa (0 = tốt nhất)')
ax.legend(); ax.set_title('Bài 7 — Tọa độ song song 4 mục tiêu trên tập Pareto')
plt.tight_layout(); savefig('bai07_parallel')

save_summary('bai07_summary', "\n".join(out))
print('BÀI 7 — HOÀN TẤT')

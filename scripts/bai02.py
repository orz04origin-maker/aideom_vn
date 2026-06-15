# -*- coding: utf-8 -*-
"""Bài 2 — LP phân bổ ngân sách 4 hạng mục đầu tư số (100 nghìn tỷ VND)."""
import sys, numpy as np
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import pulp
from common import save_summary, savefig

c = np.array([0.85, 1.20, 0.95, 1.35])
NAMES = ["x1 Hạ tầng số", "x2 AI & dữ liệu", "x3 Nhân lực số", "x4 R&D"]

# ---- 2.4.1 scipy.optimize.linprog ----
A_ub = [[1, 1, 1, 1], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1],
        [0.35, -0.65, 0.35, -0.65]]          # 0.35(x1+x3) <= 0.65(x2+x4)
b_ub = [100, -25, -15, -20, -10, 0]
res = linprog(-c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * 4, method="highs")
x_sp, Z_sp = res.x, -res.fun

# ---- 2.4.2 PuLP + dual values ----
def solve_pulp(B=100, x3_min=20):
    m = pulp.LpProblem("Bai2", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i+1}", lowBound=0) for i in range(4)]
    m += pulp.lpSum(c[i] * x[i] for i in range(4))
    m += pulp.lpSum(x) <= B, "NganSach"
    m += x[0] >= 25, "MinHaTang"
    m += x[1] >= 15, "MinAI"
    m += x[2] >= x3_min, "MinNhanLuc"
    m += x[3] >= 10, "MinRD"
    m += x[1] + x[3] >= 0.35 * pulp.lpSum(x), "CongNgheChienLuoc"
    m.solve(pulp.PULP_CBC_CMD(msg=False))
    duals = {n: ct.pi for n, ct in m.constraints.items()}
    return np.array([v.value() for v in x]), pulp.value(m.objective), duals, pulp.LpStatus[m.status]

x_pl, Z_pl, duals, st = solve_pulp()

# ---- 2.4.3 Độ nhạy ngân sách ----
Bs = np.arange(100, 145, 5)
Zs = [solve_pulp(B=b)[1] for b in Bs]
plt.figure(figsize=(7, 4))
plt.plot(Bs, Zs, "o-", color="#1565c0")
slope = (Zs[1] - Zs[0]) / (Bs[1] - Bs[0])
plt.title(f"Đường cong Z*(B) — độ dốc = {slope:.2f} (= shadow price ngân sách)")
plt.xlabel("Ngân sách tổng B (nghìn tỷ VND)"); plt.ylabel("Tăng GDP kỳ vọng Z* (nghìn tỷ VND)")
savefig("bai02_sensitivity")

# ---- 2.4.4 Ràng buộc x3 >= 30 ----
x_30, Z_30, _, st30 = solve_pulp(x3_min=30)

plt.figure(figsize=(7.5, 4))
w = 0.38
plt.bar(np.arange(4) - w/2, x_pl, w, label=f"Cơ sở (Z*={Z_pl:.2f})", color="#1565c0")
plt.bar(np.arange(4) + w/2, x_30, w, label=f"x3≥30 (Z*={Z_30:.2f})", color="#e65100")
plt.xticks(range(4), NAMES, rotation=12); plt.ylabel("nghìn tỷ VND")
plt.title("Phân bổ tối ưu: cơ sở vs. ưu tiên nhân lực số"); plt.legend()
savefig("bai02_allocation")

save_summary("bai02_summary", f"""BÀI 2 — KẾT QUẢ CHÍNH
scipy.linprog : x* = {np.round(x_sp,2).tolist()}, Z* = {Z_sp:.2f} nghìn tỷ
PuLP/CBC      : x* = {np.round(x_pl,2).tolist()}, Z* = {Z_pl:.2f} ({st})
Giá đối ngẫu (shadow price):
{chr(10).join(f'  {k:<22}: {v:.4f}' for k,v in duals.items())}
Độ nhạy: Z*(100)={Zs[0]:.2f}, Z*(120)={solve_pulp(B=120)[1]:.2f}, Z*(140)={solve_pulp(B=140)[1]:.2f}
  -> mỗi 1 nghìn tỷ thêm vào ngân sách làm GDP kỳ vọng tăng {slope:.2f} nghìn tỷ (chảy hết vào R&D).
Biến thể x3>=30: {st30}, x* = {np.round(x_30,2).tolist()}, Z* = {Z_30:.2f} (giảm {Z_pl-Z_30:.2f} so với cơ sở)
""")

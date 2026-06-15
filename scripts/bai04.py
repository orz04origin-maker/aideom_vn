# -*- coding: utf-8 -*-
"""Bài 4 — LP phân bổ 50.000 tỷ VND theo 6 vùng x 4 hạng mục, có ràng buộc công bằng."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
import matplotlib.pyplot as plt
import pulp, cvxpy as cp
from common import save_summary, savefig, REGIONS_CODE, REGIONS_VI

ITEMS = ["I", "D", "AI", "H"]
BETA = np.array([            # 6 vùng x 4 hạng mục (I, D, AI, H)
    [1.15, 0.85, 0.55, 1.30],   # NMM
    [0.95, 1.25, 1.40, 1.05],   # RRD
    [1.05, 0.95, 0.85, 1.15],   # NCC
    [1.20, 0.75, 0.45, 1.35],   # CH
    [0.90, 1.30, 1.55, 1.00],   # SE
    [1.10, 0.85, 0.65, 1.25],   # MD
])
D0 = np.array([38, 78, 55, 32, 82, 48], float)
GAMMA = 0.002
BUDGET, FLOOR, CAP, H_MIN = 50000, 5000, 12000, 12000


def solve_pulp(lam=0.70, with_C5=True):
    m = pulp.LpProblem("Bai4", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", (range(6), range(4)), lowBound=0)
    m += pulp.lpSum(BETA[r, j] * x[r][j] for r in range(6) for j in range(4))
    m += pulp.lpSum(x[r][j] for r in range(6) for j in range(4)) <= BUDGET
    for r in range(6):
        m += pulp.lpSum(x[r][j] for j in range(4)) >= FLOOR
        m += pulp.lpSum(x[r][j] for j in range(4)) <= CAP
    m += pulp.lpSum(x[r][1+2] for r in range(6)) >= H_MIN          # cột H = index 3
    if with_C5:
        M = pulp.LpVariable("Dmax")
        for r in range(6):
            m += D0[r] + GAMMA * x[r][1] <= M
        for r in range(6):
            m += D0[r] + GAMMA * x[r][1] >= lam * M
    m.solve(pulp.PULP_CBC_CMD(msg=False))
    X = np.array([[x[r][j].value() if x[r][j].value() else 0 for j in range(4)] for r in range(6)])
    return X, pulp.value(m.objective), pulp.LpStatus[m.status]


# ---- Bước 0: mô hình đúng đề (λ = 0,70) -> chứng minh VÔ NGHIỆM ----
_, _, st070 = solve_pulp(lam=0.70)
need = 0.70 * D0.max()
ch_max = D0[3] + GAMMA * CAP
proof = (f"λ=0,70: yêu cầu D_r + γx_D,r ≥ 0,70·max ≥ 0,70·82 = {need:.1f} với mọi vùng.\n"
         f"  Tây Nguyên tối đa đạt 32 + 0,002·12.000 = {ch_max:.1f} < {need:.1f} (trần vùng C3) "
         f"=> mô hình VÔ NGHIỆM về mặt toán học (solver: {st070}).")

# ---- 4.4.1 Giải với λ = 0,68 (nới tối thiểu để khả thi) ----
LAM = 0.68
X1, Z1, st1 = solve_pulp(lam=LAM)

# ---- 4.4.2 CVXPY đối chiếu ----
xc = cp.Variable((6, 4), nonneg=True)
M = cp.Variable()
cons = [cp.sum(xc) <= BUDGET, cp.sum(xc, axis=1) >= FLOOR, cp.sum(xc, axis=1) <= CAP,
        cp.sum(xc[:, 3]) >= H_MIN]
cons += [D0[r] + GAMMA * xc[r, 1] <= M for r in range(6)]
cons += [D0[r] + GAMMA * xc[r, 1] >= LAM * M for r in range(6)]
prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(BETA, xc))), cons)
prob.solve()
Z2, X2 = prob.value, xc.value

# ---- 4.4.3 Heatmap phân bổ ----
def heatmap(X, title, name):
    plt.figure(figsize=(7, 4.2))
    im = plt.imshow(X, cmap="YlGnBu")
    plt.colorbar(im, label="tỷ VND")
    plt.xticks(range(4), ["Hạ tầng I", "CĐS D", "AI", "Nhân lực H"])
    plt.yticks(range(6), REGIONS_VI)
    for r in range(6):
        for j in range(4):
            plt.text(j, r, f"{X[r,j]:,.0f}", ha="center", va="center", fontsize=8,
                     color="white" if X[r, j] > X.max() * .6 else "black")
    plt.title(title); savefig(name)

heatmap(X1, f"Phân bổ tối ưu CÓ công bằng (λ={LAM}) — Z* = {Z1:,.0f} tỷ", "bai04_heatmap_equity")

# ---- 4.4.4 Bỏ C5: chi phí của công bằng ----
X0, Z0, _ = solve_pulp(with_C5=False)
heatmap(X0, f"Phân bổ tối ưu KHÔNG ràng buộc công bằng — Z* = {Z0:,.0f} tỷ", "bai04_heatmap_noequity")

# Đường cong Z*(λ): cái giá của mức độ công bằng
lams = np.arange(0.50, 0.681, 0.02)
Zl = [solve_pulp(lam=l)[1] for l in lams]
plt.figure(figsize=(7, 4))
plt.plot(lams, Zl, "o-", color="#1565c0")
plt.axhline(Z0, ls="--", color="#2e7d32", label=f"Không C5: Z*={Z0:,.0f}")
plt.xlabel("Mức công bằng λ"); plt.ylabel("Z* (tỷ VND GDP gain)")
plt.title("Đánh đổi hiệu quả – công bằng: Z*(λ)"); plt.legend()
savefig("bai04_lambda_curve")

dfX = pd.DataFrame(X1, index=REGIONS_CODE, columns=ITEMS).round(0)
save_summary("bai04_summary", f"""BÀI 4 — KẾT QUẢ CHÍNH
{proof}
=> Xử lý: (i) giải với λ=0,68 (nới tối thiểu); hoặc (ii) nâng trần Tây Nguyên lên 12.700 tỷ.

[λ=0,68] PuLP/CBC: Z* = {Z1:,.1f} tỷ VND ({st1}); CVXPY: Z* = {Z2:,.1f} (chênh {abs(Z1-Z2):.2f} ~ 0, hai solver TRÙNG nhau)
Phân bổ tối ưu (tỷ VND):
{dfX.to_string()}
Tổng theo vùng: {np.round(X1.sum(axis=1),0).tolist()}
Chỉ số số hóa sau đầu tư D_r + γx_D: {np.round(D0 + GAMMA*X1[:,1],1).tolist()} (yêu cầu ≥ {LAM}·max)

[Không C5] Z* = {Z0:,.1f} tỷ; phân bổ dồn về: SE-AI={X0[4,2]:,.0f}, RRD-AI={X0[1,2]:,.0f}
CHI PHÍ CÔNG BẰNG = Z0 - Z1 = {Z0-Z1:,.1f} tỷ VND GDP gain ({100*(Z0-Z1)/Z0:.1f}% của Z không ràng buộc)
Đường Z*(λ): {dict(zip(np.round(lams,2), np.round(Zl,0)))}
""")

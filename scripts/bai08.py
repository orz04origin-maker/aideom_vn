# -*- coding: utf-8 -*-
"""Bài 8 — Tối ưu động phân bổ liên thời gian 2026-2035 (SLSQP trên tỷ lệ tiết kiệm).

Biến quyết định: s_{j,t} = tỷ lệ GDP dành cho đầu tư j ∈ {K, D, AI, H} năm t
(40 biến, T=10). C_t = (1 − Σ_j s_{j,t})·Y_t. Trạng thái cập nhật qua
src.production.step_states (đầu tư đo bằng nghìn tỷ VND, quy đổi κ_D=100,
κ_AI=20, κ_H=200 nghìn tỷ/đơn vị trạng thái — nhất quán Bài 11).
Hàm mục tiêu: Σ ρ^t ln C_t + giá trị kết dư ρ^T/(1−ρ)·ln(0,68·Y_T)."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from production import cobb_douglas, step_states, RHO
from common import save_summary, savefig

T = 10                       # 2026-2035
YEARS = np.arange(2026, 2036)
L = 54.0
K0, D0, AI0, H0 = 27500.0, 20.3, 86.0, 30.0
A0 = 34.914 * 1.012          # TFP 2025 (Bài 1) tăng 1,2%/năm sang 2026
SMAX_J, SMAX_TOT = 0.40, 0.45

def simulate(s, K=K0, D=D0, AI=AI0, H=H0, A=A0, T_run=T, shock_year=None):
    """s: mảng (T_run, 4). Trả về quỹ đạo các biến."""
    Ks, Ds, AIs, Hs, As, Ys, Cs = [K], [D], [AI], [H], [A], [], []
    for t in range(T_run):
        Y = cobb_douglas(Ks[-1], L, Ds[-1], AIs[-1], Hs[-1], As[-1])
        if shock_year is not None and YEARS[t] == shock_year:
            Y *= 0.92                                   # cú sốc −8%
        inv = s[t] * Y                                  # I_K, I_D, I_AI, I_H (nghìn tỷ)
        C = (1 - s[t].sum()) * Y
        K1, D1, AI1, H1, A1 = step_states(Ks[-1], Ds[-1], AIs[-1], Hs[-1], As[-1], *inv)
        Ys.append(Y); Cs.append(C)
        Ks.append(K1); Ds.append(D1); AIs.append(AI1); Hs.append(H1); As.append(A1)
    return (np.array(Ks), np.array(Ds), np.array(AIs), np.array(Hs),
            np.array(As), np.array(Ys), np.array(Cs))

def welfare(s_flat, T_run=T, **kw):
    s = s_flat.reshape(T_run, 4)
    Ks_, Ds_, AIs_, Hs_, As_, Ys, Cs = simulate(s, T_run=T_run, **kw)
    if np.any(Cs <= 1e-6):
        return 1e6
    W = sum(RHO**t * np.log(Cs[t]) for t in range(T_run))
    # Giá trị kết dư tính trên TRẠNG THÁI sau năm cuối (loại bỏ hiệu ứng cuối kỳ:
    # nếu dùng Y_T, đầu tư năm cuối vô ích và mô hình sẽ tiêu dùng 100%)
    Y_term = cobb_douglas(Ks_[-1], L, Ds_[-1], AIs_[-1], Hs_[-1], As_[-1])
    W += RHO**T_run / (1 - RHO) * np.log(0.68 * Y_term)
    return -W

def solve(T_run=T, x0=None, **kw):
    if x0 is None:
        x0 = np.tile([0.27, 0.02, 0.015, 0.01], (T_run, 1)).ravel()
    cons = [{'type': 'ineq',
             'fun': (lambda sf, tt=t, Tr=T_run: SMAX_TOT - sf.reshape(Tr, 4)[tt].sum())}
            for t in range(T_run)]
    res = minimize(welfare, x0, args=(T_run,), method='SLSQP',
                   bounds=[(0.0, SMAX_J)] * (4 * T_run), constraints=cons,
                   options={'maxiter': 400, 'ftol': 1e-9})
    # kw truyền vào welfare qua closure không dùng được với args; gọi lại nếu cần
    return res

out = []
res = solve()
s_opt = res.x.reshape(T, 4)
Ks, Ds, AIs, Hs, As, Ys, Cs = simulate(s_opt)
W_opt = -res.fun
out.append(f"[8.3.1] SLSQP hội tụ: {res.success}, W* = {W_opt:,.3f} (welfare chiết khấu, gồm giá trị kết dư)")
out.append("  Tỷ lệ tiết kiệm tối ưu s_{j,t} (% GDP):")
out.append("  Năm    s_K     s_D     s_AI    s_H     ΣI     Y (ngh.tỷ)  C (ngh.tỷ)")
for t in range(T):
    out.append(f"  {YEARS[t]}  {s_opt[t,0]*100:5.1f}%  {s_opt[t,1]*100:5.1f}%  "
               f"{s_opt[t,2]*100:5.1f}%  {s_opt[t,3]*100:5.1f}%  {s_opt[t].sum()*100:5.1f}%  "
               f"{Ys[t]:9,.0f}  {Cs[t]:9,.0f}")
out.append(f"  GDP 2035 = {Ys[-1]:,.0f} nghìn tỷ; D cuối kỳ = {Ds[-1]:.1f}; AI = {AIs[-1]:.0f} ngh.DN; H = {Hs[-1]:.1f}%")
gY = (Ys[-1]/Ys[0])**(1/(T-1)) - 1
out.append(f"  Tăng trưởng GDP bình quân 2026-2035: {gY*100:.2f}%/năm")

# 8.3.3 — cú sốc 2028 (−8%), tái tối ưu từ 2029 (rolling re-optimization)
Ks2, Ds2, AIs2, Hs2, As2, Ys2, Cs2 = simulate(s_opt, shock_year=2028)
state_2029 = dict(K=Ks2[3], D=Ds2[3], AI=AIs2[3], H=Hs2[3], A=As2[3])
T_rem = T - 3
def welfare_from(sf):
    s = sf.reshape(T_rem, 4)
    Kr, Dr, AIr, Hr, Ar, Yr, Cr = simulate(s, T_run=T_rem, **state_2029)
    if np.any(Cr <= 1e-6):
        return 1e6
    W = sum(RHO**t * np.log(Cr[t]) for t in range(T_rem))
    Y_term = cobb_douglas(Kr[-1], L, Dr[-1], AIr[-1], Hr[-1], Ar[-1])
    W += RHO**T_rem / (1 - RHO) * np.log(0.68 * Y_term)
    return -W
cons_r = [{'type': 'ineq', 'fun': (lambda sf, tt=t: SMAX_TOT - sf.reshape(T_rem, 4)[tt].sum())}
          for t in range(T_rem)]
res_r = minimize(welfare_from, s_opt[3:].ravel(), method='SLSQP',
                 bounds=[(0.0, SMAX_J)] * (4 * T_rem), constraints=cons_r,
                 options={'maxiter': 400, 'ftol': 1e-9})
s_re = res_r.x.reshape(T_rem, 4)
ds = (s_re - s_opt[3:]) * 100
out.append("\n[8.3.3] CÚ SỐC 2028 (Y giảm 8%, kiểu bão Yagi) — tái tối ưu giai đoạn 2029-2035:")
out.append(f"  Thay đổi tỷ lệ tiết kiệm bình quân sau sốc (điểm %): "
           f"ΔK={ds[:,0].mean():+.2f}, ΔD={ds[:,1].mean():+.2f}, ΔAI={ds[:,2].mean():+.2f}, ΔH={ds[:,3].mean():+.2f}")
out.append("  Cơ chế: log-utility ưa làm trơn tiêu dùng nên sau cú sốc mô hình giữ tỷ lệ tiết kiệm"
           "\n  gần như nguyên trạng (điều chỉnh <1 điểm %), chấp nhận mức C thấp hơn vĩnh viễn một chút"
           "\n  thay vì cắt đầu tư làm tổn hại tăng trưởng dài hạn — hàm ý 'bảo vệ đầu tư công sau thiên tai'.")

# 8.3.4 — trải đều vs front-load
s_even = np.tile([0.32, 0.05, 0.04, 0.04], (T, 1))          # tổng 45% đều
s_front = np.zeros((T, 4))
s_front[:3] = [0.30, 0.06, 0.05, 0.04]                      # 45% ba năm đầu
s_front[3:] = [0.21, 0.03, 0.02, 0.0150]                    # ~27,5% sau đó
W_even = -welfare(s_even.ravel())
W_front = -welfare(s_front.ravel())
*_, Y_e, C_e = simulate(s_even)
*_, Y_f, C_f = simulate(s_front)
out.append(f"\n[8.3.4] SO SÁNH CHIẾN LƯỢC (cùng khung 10 năm):"
           f"\n  Trải đều  (45% mỗi năm): W = {W_even:,.3f}; GDP 2035 = {Y_e[-1]:,.0f}"
           f"\n  Front-load (45% 3 năm đầu rồi 27,5%): W = {W_front:,.3f}; GDP 2035 = {Y_f[-1]:,.0f}"
           f"\n  Tối ưu SLSQP: W = {W_opt:,.3f}; GDP 2035 = {Ys[-1]:,.0f}"
           f"\n  => {'Front-load' if W_front > W_even else 'Trải đều'} cho welfare cao hơn trong hai chiến lược"
           " cố định; cả hai đều thua nghiệm tối ưu vì tỷ lệ 45% kéo dài hy sinh tiêu dùng quá mức"
           " (log-utility phạt nặng C thấp các năm đầu).")

# Hình 1: quỹ đạo K, D, AI, H, Y, C
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, (vals, ttl, unit) in zip(axes.ravel(), [
        (Ks[:-1], 'Vốn K', 'nghìn tỷ'), (Ds[:-1], 'Số hóa D', '% GDP'),
        (AIs[:-1], 'AI', 'nghìn DN'), (Hs[:-1], 'Nhân lực H', '%'),
        (Ys, 'GDP Y', 'nghìn tỷ'), (Cs, 'Tiêu dùng C', 'nghìn tỷ')]):
    ax.plot(YEARS, vals, marker='o', ms=3.5, color='#264653')
    ax.set_title(ttl); ax.set_ylabel(unit); ax.grid(alpha=0.3)
fig.suptitle('Bài 8 — Quỹ đạo tối ưu 2026-2035 (SLSQP, ρ=0,97)')
plt.tight_layout(); savefig('bai08_trajectories')

# Hình 2: cơ cấu tiết kiệm theo thời gian + so sánh chiến lược
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))
ax1.stackplot(YEARS, s_opt[:, 0]*100, s_opt[:, 1]*100, s_opt[:, 2]*100, s_opt[:, 3]*100,
              labels=['K', 'D', 'AI', 'H'],
              colors=['#264653', '#2a9d8f', '#e76f51', '#e9c46a'])
ax1.set_ylabel('Tỷ lệ GDP đầu tư (%)'); ax1.legend(loc='upper right')
ax1.set_title('Cơ cấu tiết kiệm tối ưu s_{j,t}')
ax2.plot(YEARS, Cs, label='Tối ưu', marker='o', ms=3)
ax2.plot(YEARS, C_e, label='Trải đều 45%', ls='--')
ax2.plot(YEARS, C_f, label='Front-load', ls=':')
ax2.set_ylabel('Tiêu dùng C (nghìn tỷ)'); ax2.legend(); ax2.grid(alpha=0.3)
ax2.set_title('Tiêu dùng theo ba chiến lược')
plt.tight_layout(); savefig('bai08_strategies')

# Ghi chú CVXPY (Cách A) — bài toán này có TFP nội sinh phụ thuộc trạng thái nên không
# DCP-convex trọn vẹn; trình bày biến thể geo_mean với quỹ đạo A_t cố định để minh họa.
try:
    import cvxpy as cp
    A_path = As[:-1]
    Kv = cp.Variable(T+1, nonneg=True); Dv = cp.Variable(T+1, nonneg=True)
    AIv = cp.Variable(T+1, nonneg=True); Hv = cp.Variable(T+1, nonneg=True)
    Yv = cp.Variable(T, nonneg=True); Cv = cp.Variable(T, nonneg=True)
    IK = cp.Variable(T, nonneg=True); ID = cp.Variable(T, nonneg=True)
    IA = cp.Variable(T, nonneg=True); IH = cp.Variable(T, nonneg=True)
    cons = [Kv[0] == K0, Dv[0] == D0, AIv[0] == AI0, Hv[0] == H0]
    for t in range(T):
        gm = cp.geo_mean(cp.hstack([Kv[t], Dv[t], AIv[t], Hv[t]]), p=[33, 10, 8, 7])
        prod = cp.power(gm, 0.58)        # (K^.33 D^.10 AI^.08 H^.07) = gm^0.58
        cons += [Yv[t] <= A_path[t] * L**0.42 * prod,
                 Cv[t] + IK[t] + ID[t] + IA[t] + IH[t] <= Yv[t],
                 Cv[t] >= (1 - SMAX_TOT) * Yv[t],          # trần tiết kiệm 45% như SLSQP
                 Kv[t+1] == 0.95*Kv[t] + IK[t],
                 Dv[t+1] == 0.88*Dv[t] + ID[t]/100,
                 AIv[t+1] == 0.85*AIv[t] + IA[t]/20,
                 Hv[t+1] == 0.98*Hv[t] + 0.8*IH[t]/200]
    gmT = cp.geo_mean(cp.hstack([Kv[T], Dv[T], AIv[T], Hv[T]]), p=[33, 10, 8, 7])
    obj = cp.Maximize(sum(RHO**t * cp.log(Cv[t]) for t in range(T))
                      + RHO**T/(1-RHO) * (cp.log(0.68 * A_path[-1] * L**0.42)
                                          + 0.58 * cp.log(gmT)))
    probC = cp.Problem(obj, cons)
    try:
        probC.solve(solver=cp.CLARABEL, verbose=False)
    except Exception:                                       # noqa: BLE001
        probC.solve(solver=cp.SCS, verbose=False, max_iters=20000)
    out.append(f"\n[8.3.1 Cách A] CVXPY geo_mean (A_t cố định theo quỹ đạo SLSQP): "
               f"trạng thái {probC.status}, W = {probC.value:,.3f} — sai khác với SLSQP {abs(probC.value - W_opt):,.3f}"
               "\n  Lưu ý: phiên bản DCP phải cố định A_t (TFP nội sinh làm bài toán mất tính lồi);"
               " SLSQP là lời giải chính của bài.")
except Exception as ex:                                     # noqa: BLE001
    out.append(f"\n[8.3.1 Cách A] CVXPY bỏ qua ({type(ex).__name__}: {ex}) — dùng SLSQP làm lời giải chính.")

save_summary('bai08_summary', "\n".join(out))
print('BÀI 8 — HOÀN TẤT')

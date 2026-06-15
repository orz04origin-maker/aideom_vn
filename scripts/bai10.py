# -*- coding: utf-8 -*-
"""Bài 10 — Quy hoạch ngẫu nhiên hai giai đoạn (Pyomo + HiGHS).

V1: đúng đặc tả đề bài (mục tiêu tuyến tính trung lập rủi ro). Kết quả VSS = EVPI = 0
    — một kết quả 'âm tính' có giá trị sư phạm, được giải thích cơ chế.
V2: bổ sung nhu cầu đào tạo lại theo kịch bản req_s với phạt thiếu hụt 6,0/đơn vị
    (chi phí xã hội khi thiếu năng lực đào tạo lại trong khủng hoảng)
    -> VSS > 0, EVPI > 0: minh họa trọn vẹn giá trị của tư duy xác suất."""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pyomo.environ as pyo
from common import save_summary, savefig

J = ['I', 'D', 'AI', 'H']
S = ['s1', 's2', 's3', 's4']
P = {'s1': 0.30, 's2': 0.45, 's3': 0.20, 's4': 0.05}
BETA0 = {'I': 1.00, 'D': 1.10, 'AI': 1.25, 'H': 0.95}
BETA_S = {('s1','I'):1.25, ('s1','D'):1.35, ('s1','AI'):1.55, ('s1','H'):1.05,
          ('s2','I'):1.00, ('s2','D'):1.10, ('s2','AI'):1.25, ('s2','H'):0.95,
          ('s3','I'):0.75, ('s3','D'):0.85, ('s3','AI'):0.90, ('s3','H'):1.00,
          ('s4','I'):0.40, ('s4','D'):0.50, ('s4','AI'):0.55, ('s4','H'):1.10}
REQ = {'s1': 0.0, 's2': 5000.0, 's3': 15000.0, 's4': 28000.0}   # nhu cầu đào tạo lại
PEN = 6.0
B1, B2 = 65000.0, 15000.0

def get_solver():
    try:
        s = pyo.SolverFactory('appsi_highs')
        if s.available():
            return s
    except Exception:                                        # noqa: BLE001
        pass
    return pyo.SolverFactory('cbc')

SOLVER = get_solver()

def solve_sp(version, fix_x=None, scenarios=None, probs=None):
    """SP tổng quát. version='V1' (đặc tả gốc) hoặc 'V2' (có req+penalty)."""
    scen = scenarios or S
    pr = probs or {s: P[s] for s in scen}
    m = pyo.ConcreteModel()
    m.x = pyo.Var(J, within=pyo.NonNegativeReals)
    m.y = pyo.Var(scen, J, within=pyo.NonNegativeReals)
    m.short = pyo.Var(scen, within=pyo.NonNegativeReals)
    m.b1 = pyo.Constraint(expr=sum(m.x[j] for j in J) <= B1)
    m.b2 = pyo.Constraint(scen, rule=lambda m, s: sum(m.y[s, j] for j in J) <= B2)
    m.link = pyo.Constraint(scen, rule=lambda m, s: m.y[s, 'AI'] <= 0.5 * m.x['H'])
    if version == 'V2':
        m.req = pyo.Constraint(scen, rule=lambda m, s:
                               m.x['H'] + m.y[s, 'H'] + m.short[s] >= REQ[s])
        def obj(m):
            return sum(pr[s] * (sum(BETA_S[s, j] * (m.x[j] + m.y[s, j]) for j in J)
                                - PEN * m.short[s]) for s in scen)
    else:
        def obj(m):
            return (sum(BETA0[j] * m.x[j] for j in J)
                    + sum(pr[s] * sum(BETA_S[s, j] * m.y[s, j] for j in J) for s in scen))
    m.obj = pyo.Objective(rule=obj, sense=pyo.maximize)
    if fix_x is not None:
        for j in J:
            m.x[j].fix(fix_x[j])
    SOLVER.solve(m)
    xv = {j: pyo.value(m.x[j]) for j in J}
    return pyo.value(m.obj), xv, m

def solve_ev(version):
    """Bài toán EV: thay tham số ngẫu nhiên bằng kỳ vọng."""
    bbar = {j: sum(P[s] * BETA_S[s, j] for s in S) for j in J}
    rbar = sum(P[s] * REQ[s] for s in S)
    m = pyo.ConcreteModel()
    m.x = pyo.Var(J, within=pyo.NonNegativeReals)
    m.y = pyo.Var(J, within=pyo.NonNegativeReals)
    m.short = pyo.Var(within=pyo.NonNegativeReals)
    m.b1 = pyo.Constraint(expr=sum(m.x[j] for j in J) <= B1)
    m.b2 = pyo.Constraint(expr=sum(m.y[j] for j in J) <= B2)
    m.link = pyo.Constraint(expr=m.y['AI'] <= 0.5 * m.x['H'])
    if version == 'V2':
        m.req = pyo.Constraint(expr=m.x['H'] + m.y['H'] + m.short >= rbar)
        m.obj = pyo.Objective(expr=sum(bbar[j] * (m.x[j] + m.y[j]) for j in J)
                              - PEN * m.short, sense=pyo.maximize)
    else:
        m.obj = pyo.Objective(expr=sum(BETA0[j] * m.x[j] for j in J)
                              + sum(bbar[j] * m.y[j] for j in J), sense=pyo.maximize)
    SOLVER.solve(m)
    return pyo.value(m.obj), {j: pyo.value(m.x[j]) for j in J}

def solve_ws(version):
    """Wait-and-see: giải tất định từng kịch bản (x và y cùng thích nghi)."""
    vals = {}
    for s in S:
        v, _, _ = solve_sp(version, scenarios=[s], probs={s: 1.0})
        vals[s] = v
    return vals

out = []
for ver, label in [('V1', 'V1 — ĐÚNG ĐẶC TẢ ĐỀ BÀI'), ('V2', 'V2 — BỔ SUNG NHU CẦU ĐÀO TẠO LẠI THEO KỊCH BẢN')]:
    sp_val, sp_x, _ = solve_sp(ver)
    ev_val, ev_x = solve_ev(ver)
    eev_val, _, _ = solve_sp(ver, fix_x=ev_x)
    ws = solve_ws(ver)
    ews = sum(P[s] * ws[s] for s in S)
    vss = sp_val - eev_val
    evpi = ews - sp_val
    out.append(f"\n========== {label} ==========")
    out.append(f"[10.5.1] First-stage SP : x = " +
               ", ".join(f"{j}={sp_x[j]:,.0f}" for j in J) + f";  SP = {sp_val:,.2f}")
    out.append(f"[10.5.2] First-stage EV : x = " +
               ", ".join(f"{j}={ev_x[j]:,.0f}" for j in J) + f";  EV = {ev_val:,.2f}; EEV = {eev_val:,.2f}")
    out.append(f"[10.5.3] WS theo kịch bản: " + ", ".join(f"{s}={ws[s]:,.0f}" for s in S)
               + f";  E[WS] = {ews:,.2f}")
    out.append(f"          VSS = SP − EEV = {vss:,.2f};  EVPI = E[WS] − SP = {evpi:,.2f}")
    if ver == 'V1':
        out.append("  GIẢI THÍCH VSS = EVPI = 0: (i) mục tiêu tuyến tính trung lập rủi ro;"
                   "\n  (ii) lợi ích first-stage β'x KHÔNG phụ thuộc kịch bản; (iii) recourse y^s"
                   "\n  hoàn toàn thích nghi và ràng buộc liên kết y_AI ≤ 0,5x_H không trói tại tối ưu"
                   "\n  (x* dồn hết vào AI, mọi kịch bản đều chỉnh y vào hạng mục tốt nhất còn lại)."
                   "\n  => Khi không có cơ chế nào 'thưởng' cho phòng ngừa, lời giải tất định = lời giải"
                   "\n  ngẫu nhiên. Đây là lý do V2 thêm nhu cầu đào tạo lại req_s (cao trong khủng hoảng)"
                   "\n  với phạt thiếu hụt 6,0 — mô phỏng chi phí xã hội khi cú sốc xảy ra mà năng lực"
                   "\n  đào tạo lại không có sẵn (logic 'nhân lực số = hàng hóa bảo hiểm', Mục 10).")
    else:
        out.append(f"  Ý NGHĨA: SP chuyển {sp_x['H']:,.0f} tỷ sang H ngay từ giai đoạn 1 (EV chỉ {ev_x['H']:,.0f});"
                   f"\n  VSS = {vss:,.2f} tỷ GDP = lợi ích THUẦN của việc ra quyết định có xét xác suất;"
                   f"\n  EVPI = {evpi:,.2f} tỷ = mức tối đa đáng chi cho hệ thống dự báo hoàn hảo.")

# 10.5.4 — Robust min-max-regret trên V2
ws2 = solve_ws('V2')
m = pyo.ConcreteModel()
m.x = pyo.Var(J, within=pyo.NonNegativeReals)
m.y = pyo.Var(S, J, within=pyo.NonNegativeReals)
m.short = pyo.Var(S, within=pyo.NonNegativeReals)
m.theta = pyo.Var()
m.b1 = pyo.Constraint(expr=sum(m.x[j] for j in J) <= B1)
m.b2 = pyo.Constraint(S, rule=lambda m, s: sum(m.y[s, j] for j in J) <= B2)
m.link = pyo.Constraint(S, rule=lambda m, s: m.y[s, 'AI'] <= 0.5 * m.x['H'])
m.req = pyo.Constraint(S, rule=lambda m, s: m.x['H'] + m.y[s, 'H'] + m.short[s] >= REQ[s])
def regret_rule(m, s):
    val_s = sum(BETA_S[s, j] * (m.x[j] + m.y[s, j]) for j in J) - PEN * m.short[s]
    return ws2[s] - val_s <= m.theta
m.reg = pyo.Constraint(S, rule=regret_rule)
m.obj = pyo.Objective(expr=m.theta, sense=pyo.minimize)
SOLVER.solve(m)
rx = {j: pyo.value(m.x[j]) for j in J}
out.append(f"\n[10.5.4] ROBUST MIN-MAX-REGRET (trên V2): x = " +
           ", ".join(f"{j}={rx[j]:,.0f}" for j in J) +
           f"; max-regret θ* = {pyo.value(m.theta):,.2f} tỷ")
sp_val2, sp_x2, _ = solve_sp('V2')
out.append(f"  So với SP (x_H={sp_x2['H']:,.0f}): robust đẩy x_H lên {rx[j] if False else rx['H']:,.0f} tỷ —"
           "\n  nhà hoạch định cực-thận-trọng mua nhiều 'bảo hiểm nhân lực' hơn nữa, chấp nhận"
           "\n  hy sinh giá trị kỳ vọng để khống chế kịch bản xấu nhất (tiêu chí Savage).")

# Hình 1: cơ cấu first-stage theo 3 cách tiếp cận (V2)
ev_val2, ev_x2 = solve_ev('V2')
fig, ax = plt.subplots(figsize=(9, 5))
labels = ['EV (tất định)', 'SP (ngẫu nhiên)', 'Robust (min-max-regret)']
data = np.array([[ev_x2[j] for j in J], [sp_x2[j] for j in J], [rx[j] for j in J]])
bottom = np.zeros(3)
cols = {'I': '#264653', 'D': '#2a9d8f', 'AI': '#e76f51', 'H': '#e9c46a'}
for k, j in enumerate(J):
    ax.bar(labels, data[:, k], bottom=bottom, label=j, color=cols[j])
    bottom += data[:, k]
ax.set_ylabel('Ngân sách giai đoạn 1 (tỷ VND)')
ax.set_title('Bài 10 — Cơ cấu quyết định here-and-now theo ba triết lý ra quyết định (V2)')
ax.legend(title='Hạng mục')
plt.tight_layout(); savefig('bai10_firststage')

# Hình 2: giá trị theo kịch bản + VSS/EVPI
fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 5))
xpos = np.arange(4)
axL.bar(xpos, [ws2[s] for s in S], color='#2a9d8f', alpha=0.9)
axL.set_xticks(xpos); axL.set_xticklabels(['Lạc quan', 'Cơ sở', 'Bi quan', 'Khủng hoảng'])
axL.set_ylabel('Giá trị WS_s (tỷ)'); axL.set_title('Giá trị wait-and-see từng kịch bản (V2)')
eev2v, _, _ = solve_sp('V2', fix_x=ev_x2)
ews2 = sum(P[s] * ws2[s] for s in S)
bars = {'EEV\n(quyết định tất định)': eev2v, 'SP\n(ngẫu nhiên)': sp_val2, 'E[WS]\n(thông tin hoàn hảo)': ews2}
axR.bar(list(bars.keys()), list(bars.values()), color=['#bbbbbb', '#264653', '#e9c46a'])
for k, (kk, v) in enumerate(bars.items()):
    axR.text(k, v + 100, f'{v:,.0f}', ha='center', fontsize=9)
axR.set_ylim(min(bars.values()) * 0.97, max(bars.values()) * 1.02)
axR.set_ylabel('Giá trị kỳ vọng (tỷ)')
axR.set_title(f'VSS = {sp_val2-eev2v:,.0f};  EVPI = {ews2-sp_val2:,.0f}')
plt.tight_layout(); savefig('bai10_vss_evpi')

save_summary('bai10_summary', "\n".join(out))
print('BÀI 10 — HOÀN TẤT')

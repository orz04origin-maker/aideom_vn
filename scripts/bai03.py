# -*- coding: utf-8 -*-
"""Bài 3 — Chỉ số ưu tiên ngành Priority_i cho 10 ngành Việt Nam."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
import matplotlib.pyplot as plt
from common import load_sectors, save_summary, savefig
from mcdm import minmax_norm

df = load_sectors()
# 7 chỉ số theo đề (dùng năng suất thật suy ra từ CSV thay vì lấy tỷ trọng GDP làm proxy)
crit = {
    "Growth": df["growth_rate_2024_pct"].values,
    "Productivity": df["productivity_million_VND"].values,
    "Spillover": df["spillover_coef_0_1"].values,
    "Export": df["export_billion_USD"].values,
    "Employment": df["labor_million"].values,
    "AIReadiness": df["ai_readiness_0_100"].values,
    "Risk": df["automation_risk_pct"].values,   # chỉ số "xấu"
}
names = df["sector_name_vi"].tolist()

# ---- 3.4.1 Chuẩn hóa min-max (Risk đảo dấu) ----
Xn = pd.DataFrame({k: minmax_norm(v, benefit=(k != "Risk")) for k, v in crit.items()}, index=names)

def priority(weights):
    """weights: dict a1..a7 (tổng = 1); Risk trừ đi với trọng số a7."""
    good = ["Growth", "Productivity", "Spillover", "Export", "Employment", "AIReadiness"]
    s = sum(weights[g] * Xn[g].values for g in good)
    # Risk đã đảo dấu khi chuẩn hóa -> giá trị cao = rủi ro thấp; theo công thức đề,
    # Priority = Σ a_k * x̃_k(tốt) - a7 * Risk̃(gốc) = Σ a_k x̃_k + a7*(x̃_risk_đảo - 1)
    return s - weights["Risk"] * (1 - Xn["Risk"].values)

# ---- 3.4.2 Trọng số mặc định ----
w0 = {"Growth": .15, "Productivity": .15, "Spillover": .20, "Export": .15,
      "Employment": .10, "AIReadiness": .20, "Risk": .15}
df["Priority"] = priority(w0)
rank0 = df.sort_values("Priority", ascending=False)[["sector_name_vi", "Priority"]]

plt.figure(figsize=(7.5, 4.5))
r = rank0.iloc[::-1]
plt.barh(r["sector_name_vi"], r["Priority"], color="#1565c0")
plt.title("Chỉ số ưu tiên ngành Priority$_i$ (trọng số mặc định)")
plt.xlabel("Priority"); savefig("bai03_ranking")

# ---- 3.4.3 Độ nhạy theo a6 (AI Readiness) ----
a6_grid = np.arange(0.05, 0.401, 0.05)
ranks = pd.DataFrame(index=names, columns=np.round(a6_grid, 2), dtype=float)
for a6 in a6_grid:
    w = dict(w0); w["AIReadiness"] = a6
    others = [k for k in w if k != "AIReadiness"]
    scale = (1 - a6) / sum(w0[k] for k in others)
    for k in others:
        w[k] = w0[k] * scale
    p = priority(w)
    order = pd.Series(p, index=names).rank(ascending=False)
    ranks[round(a6, 2)] = order
plt.figure(figsize=(8, 4.8))
im = plt.imshow(ranks.values, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=10)
plt.colorbar(im, label="Thứ hạng (1 = ưu tiên nhất)")
plt.yticks(range(10), names); plt.xticks(range(len(a6_grid)), [f"{a:.2f}" for a in a6_grid])
plt.xlabel("Trọng số a6 (AI Readiness)"); plt.title("Độ nhạy thứ hạng theo a6")
for i in range(10):
    for j in range(len(a6_grid)):
        plt.text(j, i, int(ranks.values[i, j]), ha="center", va="center", fontsize=7)
savefig("bai03_heatmap")
top3_stable = {a: ranks[a][ranks[a] <= 3].index.tolist() for a in ranks.columns}

# ---- 3.4.4 Hai bộ trọng số chính sách ----
w_growth = {"Growth": .25, "Productivity": .20, "Spillover": .10, "Export": .20,
            "Employment": .05, "AIReadiness": .15, "Risk": .05}
w_inclusive = {"Growth": .10, "Productivity": .05, "Spillover": .25, "Export": .05,
               "Employment": .30, "AIReadiness": .10, "Risk": .15}
pg = pd.Series(priority(w_growth), index=names).sort_values(ascending=False)
pi = pd.Series(priority(w_inclusive), index=names).sort_values(ascending=False)

txt_top = "\n".join(f"  a6={a}: top-3 = {', '.join(v)}" for a, v in top3_stable.items())
save_summary("bai03_summary", f"""BÀI 3 — KẾT QUẢ CHÍNH
Ma trận chuẩn hóa (đã đảo dấu Risk):
{Xn.round(3).to_string()}

Xếp hạng Priority (trọng số mặc định):
{rank0.round(3).to_string(index=False)}

Độ nhạy a6 (AI readiness), top-3 theo từng mức:
{txt_top}

Định hướng TĂNG TRƯỞNG top-3: {', '.join(pg.index[:3])}  (điểm: {np.round(pg.values[:3],3).tolist()})
Định hướng BAO TRÙM    top-3: {', '.join(pi.index[:3])}  (điểm: {np.round(pi.values[:3],3).tolist()})
""")

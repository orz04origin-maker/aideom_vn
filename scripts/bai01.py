# -*- coding: utf-8 -*-
"""Bài 1 — Hàm sản xuất Cobb-Douglas mở rộng với AI và số hóa."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
import matplotlib.pyplot as plt
from common import load_macro, save_summary, savefig
from production import ALPHA, BETA, GAMMA, DELTA, THETA, tfp_from_data, cobb_douglas

df = load_macro()
years = df["year"].values
Y = df["GDP_trillion_VND"].values
K = np.array([16500, 17800, 19600, 21300, 23500, 25900], float)
L = np.array([53.6, 50.5, 51.7, 52.4, 52.9, 53.4], float)
D = df["digital_economy_share_GDP_pct"].values.astype(float)        # 12.0 ... 19.5
AI = np.array([55.6, 60.2, 65.4, 67.0, 73.8, 80.1], float)
H = np.array([24.1, 26.1, 26.2, 27.0, 28.4, 29.2], float)

# ---- 1.4.1 TFP A_t ----
A = tfp_from_data(Y, K, L, D, AI, H)
plt.figure(figsize=(7, 4))
plt.plot(years, A, "o-", color="#1565c0")
plt.title("Năng suất nhân tố tổng hợp (TFP) $A_t$, 2020–2025")
plt.xlabel("Năm"); plt.ylabel("$A_t$ (đơn vị mô hình)")
for x, a in zip(years, A):
    plt.annotate(f"{a:.2f}", (x, a), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
savefig("bai01_tfp")
g_A = (A[-1] / A[0]) ** (1 / 5) - 1

# ---- 1.4.2 MAPE với A trung bình ----
Abar = A.mean()
Yhat = cobb_douglas(K, L, D, AI, H, Abar)
mape = np.mean(np.abs((Y - Yhat) / Y)) * 100
plt.figure(figsize=(7, 4))
plt.plot(years, Y, "o-", label="GDP thực tế", color="#1565c0")
plt.plot(years, Yhat, "s--", label=f"GDP dự báo ($\\bar A$={Abar:.2f})", color="#e65100")
plt.title(f"GDP thực tế và dự báo từ hàm sản xuất — MAPE = {mape:.2f}%")
plt.xlabel("Năm"); plt.ylabel("GDP (nghìn tỷ VND)"); plt.legend()
savefig("bai01_fit")

# ---- 1.4.3 Phân rã tăng trưởng (growth accounting) ----
def dln(x):  # sai phân log trung bình năm 2020->2025
    return np.log(x[-1] / x[0]) / 5
contrib = {
    "Vốn K": ALPHA * dln(K), "Lao động L": BETA * dln(L), "Số hóa D": GAMMA * dln(D),
    "AI": DELTA * dln(AI), "Nhân lực số H": THETA * dln(H),
}
total = dln(Y)
contrib["TFP (phần dư)"] = total - sum(contrib.values())
tab = pd.DataFrame({
    "Đóng góp (điểm %/năm)": {k: 100 * v for k, v in contrib.items()},
    "Tỷ trọng trong tăng trưởng (%)": {k: 100 * v / total for k, v in contrib.items()},
}).round(2)
plt.figure(figsize=(7.5, 4))
keys = list(contrib)
plt.bar(keys, [100 * contrib[k] for k in keys],
        color=["#546e7a", "#90a4ae", "#1565c0", "#7b1fa2", "#2e7d32", "#e65100"])
plt.axhline(0, color="k", lw=.8)
plt.title(f"Phân rã tăng trưởng GDP bình quân 2020–2025 (tổng {100*total:.2f}%/năm)")
plt.ylabel("Điểm %/năm"); plt.xticks(rotation=20, ha="right")
savefig("bai01_decomposition")

# ---- 1.4.4 Kịch bản 2030 ----
K30, L30 = K[-1] * 1.06**5, L[-1] * 1.06**5
A30 = A[-1] * 1.012**5
Y30 = cobb_douglas(K30, L30, 30.0, 100.0, 35.0, A30)
g30 = (Y30 / Y[-1]) ** (1 / 5) - 1
# Kịch bản phụ: L tăng 1%/năm (thực tế hơn vì lực lượng lao động VN tăng chậm)
Y30b = cobb_douglas(K30, L[-1] * 1.01**5, 30.0, 100.0, 35.0, A30)
g30b = (Y30b / Y[-1]) ** (1 / 5) - 1
plt.figure(figsize=(7, 4))
plt.bar(["GDP 2025", "GDP 2030\n(đề bài: L +6%/năm)", "GDP 2030\n(L +1%/năm)"],
        [Y[-1], Y30, Y30b], color=["#90a4ae", "#1565c0", "#2e7d32"])
for i, v in enumerate([Y[-1], Y30, Y30b]):
    plt.text(i, v + 150, f"{v:,.0f}", ha="center")
plt.ylabel("nghìn tỷ VND (giá 2024)"); plt.title("Dự báo GDP Việt Nam 2030 theo kịch bản")
savefig("bai01_forecast2030")

save_summary("bai01_summary", f"""BÀI 1 — KẾT QUẢ CHÍNH
TFP A_t: {np.round(A,3).tolist()}  -> tăng bình quân {100*g_A:.2f}%/năm (xu hướng TĂNG)
A trung bình = {Abar:.3f}; MAPE = {mape:.2f}%
Phân rã tăng trưởng 2020–2025 (tổng {100*total:.2f}%/năm):
{tab.to_string()}
Dự báo 2030 (D=30, AI=100, H=35, K&L +6%/năm, TFP +1,2%/năm):
  Y_2030 = {Y30:,.0f} nghìn tỷ VND (~{Y30/12847.6*514:,.0f} tỷ USD theo tỷ giá 2025), g bình quân {100*g30:.2f}%/năm
  Biến thể L +1%/năm: Y_2030 = {Y30b:,.0f} nghìn tỷ VND, g = {100*g30b:.2f}%/năm
""")

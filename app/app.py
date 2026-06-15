# -*- coding: utf-8 -*-
"""M6 — Dashboard AIDEOM-VN (Streamlit) — điều hướng theo từng bài.

Chạy:  streamlit run app/app.py
Thanh bên: Trang chủ + Bài 1 … Bài 12. Mỗi bài hiện kết quả chính,
biểu đồ tương tác (với các bài tính nhẹ) và hình minh họa riêng.
"""
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.append(str(APP_DIR.parent / "src"))
FIGDIR = APP_DIR.parent / "outputs" / "figures"
OUTDIR = APP_DIR.parent / "outputs"

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import SCENARIOS, simulate, optimize_s5, kpi_table, composite_score
from m1_forecast import baseline_forecast
from m2_readiness import readiness_ranking
from m3_allocation import allocate, allocation_table, ITEMS
from m4_labor import netjob_for_mix, markov_projection
from m5_risk import risk_assessment, risk_flags

st.set_page_config(page_title="AIDEOM-VN", page_icon="🇻🇳", layout="wide")

# ───────────────────────── tiện ích ─────────────────────────
FIGS = {
    1: [("bai01_tfp.png", "Hình 1 · Xu hướng TFP 2020–2025"),
        ("bai01_fit.png", "Hình 2 · GDP thực tế vs dự báo (kiểm định MAPE)"),
        ("bai01_decomposition.png", "Hình 3 · Phân rã đóng góp tăng trưởng"),
        ("bai01_forecast2030.png", "Hình 4 · Dự báo GDP tới 2030")],
    2: [("bai02_allocation.png", "Phân bổ tối ưu 4 hạng mục"),
        ("bai02_sensitivity.png", "Độ nhạy Z* theo ngân sách tổng")],
    3: [("bai03_ranking.png", "Xếp hạng chỉ số ưu tiên 10 ngành"),
        ("bai03_heatmap.png", "Bản đồ nhiệt điểm theo tiêu chí")],
    4: [("bai04_heatmap_equity.png", "Phân bổ có ràng buộc công bằng (λ=0,68)"),
        ("bai04_heatmap_noequity.png", "Phân bổ khi bỏ công bằng (dồn ĐNB/ĐBSH)"),
        ("bai04_lambda_curve.png", "Đường cong Z* theo hệ số công bằng λ")],
    5: [("bai05_bc_ratio.png", "Tỷ suất lợi ích/chi phí 15 dự án"),
        ("bai05_portfolio.png", "Danh mục 9 dự án được chọn")],
    6: [("bai06_compare.png", "TOPSIS: 3 bộ trọng số (chuyên gia/entropy/AHP)"),
        ("bai06_sensitivity.png", "Độ nhạy thứ hạng theo trọng số AI")],
    7: [("bai07_pareto3d.png", "Mặt Pareto 3D (tăng trưởng–bất bình đẳng–phát thải)"),
        ("bai07_parallel.png", "Tọa độ song song các nghiệm Pareto")],
    8: [("bai08_trajectories.png", "Quỹ đạo tiết kiệm tối ưu K/D/AI/H 2026–2035"),
        ("bai08_strategies.png", "So sánh chiến lược: tối ưu vs cố định")],
    9: [("bai09_allocation.png", "Phân bổ x_AI / x_H theo 8 ngành"),
        ("bai09_sankey.png", "Dòng việc làm: tạo mới – mất – đào tạo lại")],
    10: [("bai10_firststage.png", "Quyết định giai đoạn 1 (SP vs xác định)"),
         ("bai10_vss_evpi.png", "Giá trị VSS và EVPI")],
    11: [("bai11_learning_curve.png", "Đường cong học qua các episode"),
         ("bai11_policy.png", "Chính sách π* theo trạng thái kinh tế")],
    12: [("bai12_gdp_paths.png", "Quỹ đạo GDP 5 kịch bản 2024–2030"),
         ("bai12_radar.png", "So sánh đa chiều (radar)"),
         ("bai12_tradeoff.png", "Mặt đánh đổi tăng trưởng – rủi ro")],
}


def show_figs(n):
    for fn, cap in FIGS.get(n, []):
        f = FIGDIR / fn
        if f.exists():
            st.image(str(f), caption=cap, width='stretch')


def show_summary(n):
    f = OUTDIR / f"bai{n:02d}_summary.txt"
    if f.exists():
        with st.expander("📄 Kết quả chi tiết (console output)"):
            st.code(f.read_text(encoding="utf-8"), language="text")


def metrics(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.metric(it[0], it[1], it[2] if len(it) > 2 else None)


def header(title, technique):
    st.header(title)
    st.caption(technique)


@st.cache_data(show_spinner="Đang chạy 5 kịch bản…")
def cached_kpi():
    return kpi_table()


@st.cache_data
def cached_s5():
    return optimize_s5()


@st.cache_data
def cached_forecast():
    return baseline_forecast()


@st.cache_data
def cached_readiness():
    return readiness_ranking()


# ───────────────────────── thanh bên ─────────────────────────
st.sidebar.title("🇻🇳 AIDEOM-VN")
st.sidebar.caption("Phân bổ nguồn lực Kinh tế số & AI · 2026–2030")
PAGES = [
    "🏠 Trang chủ",
    "Bài 1 · Cobb-Douglas & TFP",
    "Bài 2 · LP 4 hạng mục đầu tư",
    "Bài 3 · Ưu tiên ngành",
    "Bài 4 · LP phân bổ vùng",
    "Bài 5 · MIP chọn dự án",
    "Bài 6 · TOPSIS xếp hạng vùng",
    "Bài 7 · NSGA-II đa mục tiêu",
    "Bài 8 · Tối ưu động 10 năm",
    "Bài 9 · Mô phỏng lao động",
    "Bài 10 · Quy hoạch ngẫu nhiên",
    "Bài 11 · Q-learning",
    "Bài 12 · So sánh 5 kịch bản",
]
page = st.sidebar.radio("Nội dung", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("6 module M1–M6 · 12 bài tập · 14 unit test · dữ liệu VN 2020–2025")
i = PAGES.index(page)

# ───────────────────────── TRANG CHỦ ─────────────────────────
if i == 0:
    st.title("🇻🇳 AIDEOM-VN — Mô hình ra quyết định phát triển kinh tế trong kỷ nguyên AI")
    st.caption("Nguyên mẫu đồ án Bài 12 · 6 module M1–M6 tích hợp 12 kỹ thuật · "
               "mô phỏng 5 kịch bản phân bổ ngân sách 2026–2030")
    fc = cached_forecast()
    kpi = cached_kpi()
    best = kpi.loc[kpi["Điểm tổng hợp"].idxmax()]
    metrics([
        ("GDP 2030 (kịch bản cơ sở)", f"{fc.GDP.iloc[-1]:,.0f} ngh.tỷ", f"{fc.g.mean()*100:.2f}%/năm"),
        ("Kịch bản dẫn đầu", best["Kịch bản"], f"điểm {best['Điểm tổng hợp']:.2f}"),
        ("GDP 2030 cao nhất", f"{kpi['GDP 2030 (nghìn tỷ)'].max():,.0f} ngh.tỷ"),
        ("NetJob tốt nhất", f"{kpi['NetJob (triệu)'].max():.2f} triệu việc"),
    ])
    st.markdown(
        "**Cách dùng:** chọn từng **Bài** ở thanh bên trái để xem mô hình, kết quả và hình "
        "minh họa tương ứng. Trọng tâm chính sách nằm ở **Bài 12 — so sánh 5 kịch bản**."
    )
    st.divider()
    st.subheader("Quỹ đạo GDP của 5 kịch bản (xem nhanh)")
    s5, _ = cached_s5()
    scen_all = dict(SCENARIOS)
    scen_all["S5 Tối ưu cân bằng"] = s5
    figG = go.Figure()
    for name, s in scen_all.items():
        tr = simulate(s)
        figG.add_trace(go.Scatter(x=[2025] + tr.nam.tolist(), y=[12847.6] + tr.GDP.tolist(),
                                  mode="lines+markers", name=name))
    figG.update_layout(xaxis_title="Năm", yaxis_title="GDP (nghìn tỷ VND)",
                       legend=dict(orientation="h", y=-0.25), height=440)
    st.plotly_chart(figG, width='stretch')
    st.info("💡 Mẹo: thanh bên có thể thu/mở bằng nút ☰ ở góc trên bên trái.")

# ───────────────────────── BÀI 1 ─────────────────────────
elif i == 1:
    header("Bài 1 — Hàm sản xuất Cobb-Douglas mở rộng & TFP",
           "Ước lượng năng suất nhân tố tổng hợp và dự báo GDP 2026–2030")
    metrics([("Tăng TFP bình quân", "+4,70%/năm"),
             ("Sai số dự báo MAPE", "6,42%"),
             ("GDP 2030 (kịch bản trung tâm)", "18.262 ngh.tỷ", "~7,29%/năm")])
    st.markdown(
        "Mô hình **Y = A·K^0,33·L^0,42·D^0,10·AI^0,08·H^0,07** mở rộng Cobb-Douglas truyền thống "
        "bằng ba yếu tố số (D, AI, H); TFP rút ra bằng phần dư Solow từng năm. "
        "Phân rã tăng trưởng bình quân ~9,36%/năm: **TFP 49,08%**, vốn K 31,78%, số hóa D 10,37%, "
        "AI 6,24%, nhân lực H 2,87%, lao động L −0,34% — tăng trưởng đã chuyển sang dựa vào **năng suất**.")
    fc = cached_forecast()
    st.plotly_chart(px.line(fc, x="nam", y="GDP", markers=True,
                            labels={"nam": "Năm", "GDP": "GDP (nghìn tỷ VND)"},
                            title="Dự báo GDP cơ sở 2026–2030 (tương tác)"),
                    width='stretch')
    show_figs(1)
    show_summary(1)

# ───────────────────────── BÀI 2 ─────────────────────────
elif i == 2:
    header("Bài 2 — Quy hoạch tuyến tính phân bổ 4 hạng mục đầu tư số",
           "LP 100 nghìn tỷ cho Hạ tầng / AI & dữ liệu / Nhân lực / R&D")
    metrics([("Giá trị tối ưu Z*", "112,25"),
             ("Nghiệm x*", "(25; 15; 20; 40)"),
             ("Giá đối ngẫu ngân sách", "1,35")])
    st.markdown(
        "**max Z = 0,85x₁ + 1,20x₂ + 0,95x₃ + 1,35x₄** với các sàn hạng mục và ràng buộc công nghệ "
        "chiến lược x₂+x₄ ≥ 35%. Hai solver (scipy & PuLP) cho cùng nghiệm góc: dồn phần ngân sách tự do "
        "vào **R&D** (hệ số 1,35 cao nhất). Giá đối ngẫu 1,35 = mỗi đồng ngân sách thêm tạo 1,35 đồng lợi ích.")
    show_figs(2)
    show_summary(2)

# ───────────────────────── BÀI 3 ─────────────────────────
elif i == 3:
    header("Bài 3 — Chỉ số ưu tiên ngành",
           "Tổng hợp đa tiêu chí có trọng số trên 10 ngành kinh tế")
    metrics([("Ngành số 1", "CNTT-TT · 0,653"),
             ("Số 2", "CN chế biến chế tạo · 0,567"),
             ("Số 3", "Tài chính-NH · 0,436")])
    st.markdown(
        "Chuẩn hóa min-max 6 tiêu chí (quy mô, tăng trưởng, lao động, sẵn sàng số, tiềm năng AI, rủi ro "
        "thay thế). **Top-3 ổn định tuyệt đối** khi quét trọng số AI từ 0,05→0,40. Khai khoáng đứng chót "
        "dù năng suất cao nhất, vì hệ số lan tỏa thấp và tăng trưởng âm. Biến thể trọng số \"Bao trùm\" đưa "
        "Nông-Lâm-Thủy sản vào top-3 — lựa chọn trọng số chính là lựa chọn chính trị.")
    show_figs(3)
    show_summary(3)

# ───────────────────────── BÀI 4 ─────────────────────────
elif i == 4:
    header("Bài 4 — LP phân bổ 50.000 tỷ cho 6 vùng × 4 hạng mục",
           "Có ràng buộc công bằng số giữa các vùng (giải PuLP, đối chiếu CVXPY)")
    metrics([("Z* (có công bằng λ=0,68)", "54.192"),
             ("Z* (bỏ công bằng)", "68.750"),
             ("Chi phí của công bằng", "21,2%")])
    st.markdown(
        "Với **λ=0,70 đúng đề → bài toán vô nghiệm** (Tây Nguyên vượt trần hấp thụ); nới về **λ=0,68**. "
        "Bỏ ràng buộc công bằng thì vốn dồn AI vào Đông Nam Bộ & ĐBSH — \"giá của công bằng\" đo được "
        "**14.558 điểm (21,2%)**. Thử trực tiếp bên dưới:")
    cA, cB = st.columns(2)
    budget = cA.slider("Ngân sách (tỷ VND)", 30000, 80000, 50000, step=5000)
    lam = cB.slider("Hệ số công bằng λ", 0.50, 0.68, 0.68, step=0.01)
    X, Z, status = allocate(budget=budget, lam=lam)
    if status != "Optimal":
        st.error(f"LP {status}: λ quá cao so với trần vùng (đúng bài học λ=0,70 vô nghiệm). Hãy giảm λ.")
    else:
        st.success(f"Tổng lợi ích Z* = {Z:,.0f} điểm  ·  trạng thái {status}")
        dfX = allocation_table(X)
        st.plotly_chart(px.imshow(dfX[ITEMS], text_auto=".0f", aspect="auto",
                                  color_continuous_scale="YlGnBu", labels=dict(color="tỷ VND")),
                        width='stretch')
        st.dataframe(dfX.round(0), width='stretch')
    show_figs(4)
    show_summary(4)

# ───────────────────────── BÀI 5 ─────────────────────────
elif i == 5:
    header("Bài 5 — Quy hoạch nguyên 0-1: chọn danh mục 15 dự án",
           "Knapsack với ràng buộc tiên quyết / loại trừ / bắt buộc (PuLP-CBC)")
    metrics([("Dự án được chọn", "9 / 15"),
             ("Tổng lợi ích Z*", "115.400 tỷ"),
             ("Chi phí thực hiện", "59.700 tỷ")])
    st.markdown(
        "Chọn 9 dự án **{P2, P5, P7, P8, P9, P10, P12, P14, P15}**. Nút thắt thật là **trần giải ngân "
        "năm 1–2** (nới tổng ngân sách lên 100.000 tỷ vẫn không đổi danh mục). Dự án P15 (Open Data, "
        "B/C = 2,53 cao nhất) **luôn được chọn** nhờ chi phí nhỏ; ràng buộc bắt buộc P14 (an ninh mạng) "
        "không làm giảm Z* vì P14 vốn đã tối ưu.")
    show_figs(5)
    show_summary(5)

# ───────────────────────── BÀI 6 ─────────────────────────
elif i == 6:
    header("Bài 6 — TOPSIS xếp hạng mức sẵn sàng số & AI của 6 vùng",
           "8 tiêu chí · 3 bộ trọng số (chuyên gia / entropy / AHP)")
    metrics([("Vùng số 1", "Đông Nam Bộ · 0,9402"),
             ("Số 2", "ĐB Sông Hồng · 0,8981"),
             ("Tỷ số nhất quán AHP", "CR = 0,005")])
    st.markdown(
        "Hai \"đầu tàu\" (ĐNB, ĐBSH) tách hẳn nhóm sau một khoảng ~0,54 điểm. Trọng số **entropy giữ "
        "nguyên thứ hạng**; AHP có CR = 0,005 (nhất quán tốt). Khoảng cách tuyệt đối lớn giữa nhóm 3 và "
        "nhóm cuối cảnh báo: thiếu cơ chế công bằng (Bài 4), chiến lược AI quốc gia sẽ thành chiến lược của ba đô thị.")
    r2 = cached_readiness()
    st.plotly_chart(px.bar(r2, x="diem_TOPSIS", y="vung", orientation="h", color="diem_TOPSIS",
                           color_continuous_scale="Teal", labels={"diem_TOPSIS": "Điểm TOPSIS", "vung": ""},
                           title="Điểm TOPSIS 6 vùng (tương tác)"),
                    width='stretch')
    show_figs(6)
    show_summary(6)

# ───────────────────────── BÀI 7 ─────────────────────────
elif i == 7:
    header("Bài 7 — Tối ưu đa mục tiêu Pareto (NSGA-II)",
           "4 mục tiêu xung đột · pymoo · 100 nghiệm Pareto")
    metrics([("Số nghiệm Pareto", "100"),
             ("Nghiệm thỏa hiệp (GDP)", "45.310"),
             ("Đánh đổi GDP↔phát thải", "+8,4% ↔ +169,8%")])
    st.markdown(
        "Bốn mục tiêu: **tối đa** tăng trưởng GDP; **tối thiểu** bất bình đẳng vùng (MAD), phát thải, "
        "rủi ro an ninh dữ liệu. Nghiệm thỏa hiệp (TOPSIS trên tập Pareto): GDP 45.310, MAD 1.654, "
        "phát thải 1.170. Đi từ thỏa hiệp tới cực đại-GDP chỉ thêm **8,4% GDP** nhưng **+42,9% bất bình đẳng** "
        "và **+169,8% phát thải** — đường biên rất dốc về phía xấu.")
    show_figs(7)
    show_summary(7)

# ───────────────────────── BÀI 8 ─────────────────────────
elif i == 8:
    header("Bài 8 — Quy hoạch động 10 năm: quỹ đạo tiết kiệm tối ưu",
           "Tối đa phúc lợi chiết khấu · SLSQP 40 biến · TFP nội sinh")
    metrics([("Phúc lợi tối ưu W*", "322,3"),
             ("GDP 2035", "25.371 ngh.tỷ", "~7,28%/năm"),
             ("Chiến lược", "Front-load D & AI")])
    st.markdown(
        "Chọn tỷ lệ tiết kiệm s_{K,D,AI,H} cho 2026–2035. Quỹ đạo tối ưu **dồn tài sản vô hình (D, AI) "
        "vào 2–3 năm đầu** (2026: s_AI = 26,2%, s_K = 0%) rồi chuyển dần sang vốn vật chất — vì D/AI/H "
        "đi vào TFP và nhân lũy thừa lên mọi năm còn lại. Cú sốc −8% GDP năm 2028 chỉ làm dịch tỷ lệ tiết "
        "kiệm dưới 1 điểm % (log-utility làm trơn tiêu dùng).")
    show_figs(8)
    show_summary(8)

# ───────────────────────── BÀI 9 ─────────────────────────
elif i == 9:
    header("Bài 9 — Mô phỏng tác động lao động (NetJob)",
           "LP tối đa việc làm ròng 8 ngành · trần hấp thụ · CVXPY")
    metrics([("Việc làm ròng tạo thêm", "1,32 triệu"),
             ("Ngành nhận đào tạo nhiều nhất", "Nông-Lâm-TS · 19.800 tỷ"),
             ("Tỷ lệ ràng buộc", "x_H ≥ 0,82·x_AI")])
    st.markdown(
        "Phân bổ x_AI và x_H sao cho **NetJob ≥ 0** từng ngành và **tốc độ tự động hóa ≤ năng lực đào tạo "
        "lại**. Với trần hấp thụ 1.500·L, đào tạo lại dồn vào Nông-Lâm-Thủy sản (quỹ lao động 13,2 triệu lớn "
        "nhất). Xem chuyển dịch lực lượng lao động theo kịch bản:")
    s5, _ = cached_s5()
    scen_all = dict(SCENARIOS)
    scen_all["S5 Tối ưu cân bằng"] = s5
    pick = st.selectbox("Chọn kịch bản", list(scen_all.keys()), index=2)
    sv = scen_all[pick]
    path = markov_projection(sv[2], sv[3])
    dfM = pd.DataFrame(path * 100, columns=["Có việc", "Mất việc", "Đào tạo lại"])
    dfM["Năm"] = range(2025, 2025 + len(dfM))
    st.plotly_chart(px.area(dfM, x="Năm", y=["Có việc", "Mất việc", "Đào tạo lại"],
                            labels={"value": "% lực lượng lao động"},
                            title=f"Xích Markov lao động — {pick}"),
                    width='stretch')
    show_figs(9)
    show_summary(9)

# ───────────────────────── BÀI 10 ─────────────────────────
elif i == 10:
    header("Bài 10 — Quy hoạch ngẫu nhiên hai giai đoạn",
           "Đầu tư trước bất định công nghệ · VSS & EVPI · Pyomo")
    metrics([("VSS (giá trị tư duy ngẫu nhiên)", "1.978,75"),
             ("EVPI (trần giá dự báo)", "5.008,75"),
             ("Robust đẩy về nhân lực H", "36.905 tỷ")])
    st.markdown(
        "Bản đúng nguyên văn đề cho **VSS = EVPI = 0** (một *chẩn đoán*, không phải lỗi — recourse không "
        "ràng buộc chéo). Bản mở rộng có nhu cầu tối thiểu theo kịch bản: lời giải SP **tự nguyện rút 13.000 "
        "tỷ từ AI sang H**, đạt VSS = 1.978,75. Nhân lực số H đóng vai trò **tài sản bảo hiểm**: tư duy theo "
        "kịch bản đáng giá ~2.000 tỷ ngay cả khi không có thêm dữ liệu.")
    show_figs(10)
    show_summary(10)

# ───────────────────────── BÀI 11 ─────────────────────────
elif i == 11:
    header("Bài 11 — Học tăng cường Q-learning",
           "MDP 81 trạng thái × 5 hành động · chính sách thích nghi π*")
    metrics([("π* (phúc lợi/episode)", "+0,456", "vs +0,322 baseline"),
             ("Độ phủ trạng thái", "100%"),
             ("Lợi thế thích nghi", "+0,134 điểm")])
    st.markdown(
        "Chính sách π* chọn **a4 Bao trùm** tại trạng thái Việt Nam 2026 và khi suy giảm (quy tắc \"quick "
        "win\" — kích cầu bằng con người trước), nhưng chuyển sang **a1 Cân bằng** khi bùng nổ (consolidation). "
        "Thử mô phỏng một cơ cấu ngân sách công 1.000 nghìn tỷ/năm trên engine:")
    s1c, s2c, s3c, s4c = st.columns(4)
    sk = s1c.slider("K — hạ tầng (%)", 5, 70, 30)
    sd = s2c.slider("D — số hóa (%)", 5, 70, 25)
    sai = s3c.slider("AI (%)", 5, 70, 20)
    shh = 100 - sk - sd - sai
    s4c.metric("H — nhân lực (%)", f"{shh}%")
    if shh < 5:
        st.warning("Tổng K+D+AI vượt 95% — phần H dưới sàn 5%, hãy giảm bớt.")
    else:
        s_vec = np.array([sk, sd, sai, shh]) / 100
        tr = simulate(s_vec)
        nj, *_ = netjob_for_mix(s_vec[2], s_vec[3])
        metrics([("GDP 2030", f"{tr.GDP.iloc[-1]:,.0f} ngh.tỷ"),
                 ("Thất nghiệp 2030", f"{tr.u.iloc[-1]:.2f}%"),
                 ("NetJob", f"{nj:.2f} triệu"),
                 ("Điểm tổng hợp", f"{composite_score(tr):.3f}")])
        st.plotly_chart(px.line(tr, x="nam", y=["GDP"], markers=True,
                                labels={"nam": "Năm", "value": "GDP (nghìn tỷ)"}),
                        width='stretch')
    show_figs(11)
    show_summary(11)

# ───────────────────────── BÀI 12 ─────────────────────────
elif i == 12:
    header("Bài 12 — Tích hợp & so sánh 5 kịch bản chính sách S1–S5",
           "Bộ máy mô phỏng chung · điểm tổng hợp đa chỉ tiêu · Module M5 cảnh báo")
    kpi = cached_kpi()
    s5, sc5 = cached_s5()
    best = kpi.loc[kpi["Điểm tổng hợp"].idxmax()]
    metrics([("Kịch bản dẫn đầu", best["Kịch bản"], f"điểm {best['Điểm tổng hợp']:.2f}"),
             ("S5 tối ưu (SLSQP)", f"K{s5[0]:.0%}·D{s5[1]:.0%}·AI{s5[2]:.0%}·H{s5[3]:.0%}"),
             ("GDP 2030 cao nhất", f"{kpi['GDP 2030 (nghìn tỷ)'].max():,.0f} ngh.tỷ")])
    st.markdown(
        "Năm kịch bản chấm trên cùng bộ máy mô phỏng. **S5 (cân bằng số hóa–nhân lực) dẫn đầu điểm tổng "
        "hợp**; **S3 (AI dẫn dắt) có GDP cao nhất nhưng là kịch bản DUY NHẤT vi phạm cả 3 ngưỡng cảnh báo** "
        "(an ninh mạng, phụ thuộc công nghệ, thất nghiệp). Bài học: tối ưu một chỉ tiêu (GDP) không cho "
        "chính sách tốt nhất.")
    st.subheader("Bảng KPI 2030 — 5 kịch bản")
    st.dataframe(kpi.round(2), width='stretch', hide_index=True)

    st.subheader("🚨 Soát cảnh báo rủi ro theo kịch bản (Module M5)")
    scen_all = dict(SCENARIOS)
    scen_all["S5 Tối ưu cân bằng"] = s5
    pick = st.selectbox("Chọn kịch bản", list(scen_all.keys()), index=2, key="risk_pick")
    sv = scen_all[pick]
    tr = simulate(sv)
    m = risk_assessment(sv, n_sims=200)
    metrics([("Chỉ số an ninh mạng", f"{m['cyber']:.2f}"),
             ("Phụ thuộc công nghệ", f"{m['dependency']:.0%}"),
             ("Phát thải tích lũy", f"{m['emission']:.2f}"),
             ("GDP 2030 VaR 5%", f"{m['gdp_var5']:,.0f} ngh.tỷ")])
    for f in risk_flags(m, tr.u.iloc[-1]):
        (st.warning if f.startswith("⚠️") else st.success)(f)
    show_figs(12)
    show_summary(12)

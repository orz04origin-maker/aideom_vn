# -*- coding: utf-8 -*-
"""M6 — Dashboard AIDEOM-VN (Streamlit).

Chạy:  streamlit run app/app.py
4 tab: Tổng quan | Phân bổ | So sánh kịch bản | Cảnh báo rủi ro.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import SCENARIOS, simulate, optimize_s5, kpi_table, composite_score
from m1_forecast import baseline_forecast
from m2_readiness import readiness_ranking
from m3_allocation import allocate, allocation_table, ITEMS
from m4_labor import netjob_for_mix, markov_projection, SECTORS
from m5_risk import risk_assessment, risk_flags

st.set_page_config(page_title="AIDEOM-VN", page_icon="🇻🇳", layout="wide")
st.title("🇻🇳 AIDEOM-VN — Mô hình ra quyết định phát triển kinh tế trong kỷ nguyên AI")
st.caption("Nguyên mẫu đồ án Bài 12 · dữ liệu 2020-2025 · mô phỏng 2026-2030 · "
           "6 module M1-M6 tích hợp các kỹ thuật Bài 1-11")


@st.cache_data(show_spinner="Đang chạy 5 kịch bản...")
def cached_kpi():
    return kpi_table()


@st.cache_data
def cached_s5():
    return optimize_s5()


tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Tổng quan", "🧮 Phân bổ", "⚖️ So sánh kịch bản", "🚨 Cảnh báo rủi ro"])

# ----------------------------- TAB 1: TỔNG QUAN -----------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    fc = baseline_forecast()
    c1.metric("GDP 2030 (kịch bản cơ sở M1)", f"{fc.GDP.iloc[-1]:,.0f} nghìn tỷ",
              f"{fc.g.mean()*100:.2f}%/năm")
    kpi = cached_kpi()
    best = kpi.loc[kpi["Điểm tổng hợp"].idxmax()]
    c2.metric("Kịch bản dẫn đầu", best["Kịch bản"],
              f"điểm {best['Điểm tổng hợp']:.2f}")
    c3.metric("GDP 2030 tốt nhất",
              f"{kpi['GDP 2030 (nghìn tỷ)'].max():,.0f} nghìn tỷ")
    c4.metric("NetJob tốt nhất", f"{kpi['NetJob (triệu)'].max():.2f} triệu việc")

    st.subheader("M1 · Dự báo cơ sở 2026-2030 (Cobb-Douglas mở rộng, Bài 1)")
    st.plotly_chart(px.line(fc, x="nam", y="GDP", markers=True,
                            labels={"nam": "Năm", "GDP": "GDP (nghìn tỷ VND)"}),
                    use_container_width=True)

    st.subheader("M2 · Sẵn sàng số & AI của 6 vùng (TOPSIS – entropy, Bài 6)")
    r2 = readiness_ranking()
    st.plotly_chart(px.bar(r2, x="diem_TOPSIS", y="vung", orientation="h",
                           color="diem_TOPSIS", color_continuous_scale="Teal",
                           labels={"diem_TOPSIS": "Điểm TOPSIS", "vung": ""}),
                    use_container_width=True)
    st.dataframe(r2.round(4), use_container_width=True, hide_index=True)

# ----------------------------- TAB 2: PHÂN BỔ -------------------------------
with tab2:
    st.subheader("M3 · Tối ưu phân bổ vùng × hạng mục (LP – PuLP, Bài 4)")
    cA, cB = st.columns(2)
    budget = cA.slider("Ngân sách chuyển đổi số (tỷ VND)", 30000, 80000, 50000,
                       step=5000)
    lam = cB.slider("Hệ số công bằng λ (Digital Index tối thiểu so với vùng dẫn đầu)",
                    0.50, 0.68, 0.68, step=0.01)
    X, Z, status = allocate(budget=budget, lam=lam)
    if status != "Optimal":
        st.error(f"LP {status}: λ quá cao so với trần vùng (bài học λ=0,70 vô nghiệm "
                 "— xem Bài 4). Hãy giảm λ.")
    else:
        st.success(f"Tổng lợi ích Z* = {Z:,.0f} điểm (trạng thái {status})")
        dfX = allocation_table(X)
        st.plotly_chart(px.imshow(dfX[ITEMS], text_auto=".0f", aspect="auto",
                                  color_continuous_scale="YlGnBu",
                                  labels=dict(color="tỷ VND")),
                        use_container_width=True)
        st.dataframe(dfX.round(0), use_container_width=True)

    st.divider()
    st.subheader("Thử cơ cấu ngân sách công 1.000 nghìn tỷ/năm (engine Bài 8/11)")
    s1, s2_, s3_, s4_ = st.columns(4)
    sk = s1.slider("K — hạ tầng (%)", 5, 70, 30)
    sd = s2_.slider("D — số hóa (%)", 5, 70, 25)
    sai = s3_.slider("AI (%)", 5, 70, 20)
    sh = 100 - sk - sd - sai
    s4_.metric("H — nhân lực (%)", f"{sh}%")
    if sh < 5:
        st.warning("Tổng K+D+AI vượt 95% — phần H dưới sàn 5%, hãy giảm bớt.")
    else:
        s_vec = np.array([sk, sd, sai, sh]) / 100
        tr = simulate(s_vec)
        nj, *_ = netjob_for_mix(s_vec[2], s_vec[3])
        m1c, m2c, m3c, m4c = st.columns(4)
        m1c.metric("GDP 2030", f"{tr.GDP.iloc[-1]:,.0f} nghìn tỷ")
        m2c.metric("Thất nghiệp 2030", f"{tr.u.iloc[-1]:.2f}%")
        m3c.metric("NetJob", f"{nj:.2f} triệu")
        m4c.metric("Điểm tổng hợp", f"{composite_score(tr):.3f}")
        st.plotly_chart(px.line(tr, x="nam", y=["GDP"], markers=True),
                        use_container_width=True)

# ------------------------- TAB 3: SO SÁNH KỊCH BẢN --------------------------
with tab3:
    st.subheader("Bảng KPI 2030 — 5 kịch bản chính sách (Mục 15 bài báo nguồn)")
    kpi = cached_kpi()
    st.dataframe(kpi.round(2), use_container_width=True, hide_index=True)

    s5, sc5 = cached_s5()
    st.info(f"**S5 Tối ưu cân bằng** (SLSQP trên engine): "
            f"K={s5[0]:.0%} · D={s5[1]:.0%} · AI={s5[2]:.0%} · H={s5[3]:.0%} "
            f"→ điểm tổng hợp {sc5:.3f}")

    scen_all = dict(SCENARIOS)
    scen_all["S5 Tối ưu cân bằng"] = s5
    figG = go.Figure()
    for name, s in scen_all.items():
        tr = simulate(s)
        figG.add_trace(go.Scatter(x=[2025] + tr.nam.tolist(),
                                  y=[12847.6] + tr.GDP.tolist(),
                                  mode="lines+markers", name=name))
    figG.update_layout(xaxis_title="Năm", yaxis_title="GDP (nghìn tỷ VND)",
                       legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(figG, use_container_width=True)

    st.subheader("M4 · Xích Markov lao động (E – Mất việc – Đào tạo lại, Bài 9)")
    pick = st.selectbox("Chọn kịch bản", list(scen_all.keys()), index=2)
    sv = scen_all[pick]
    path = markov_projection(sv[2], sv[3])
    dfM = pd.DataFrame(path * 100, columns=["Có việc", "Mất việc", "Đào tạo lại"])
    dfM["Năm"] = range(2025, 2025 + len(dfM))
    st.plotly_chart(px.area(dfM, x="Năm",
                            y=["Có việc", "Mất việc", "Đào tạo lại"],
                            labels={"value": "% lực lượng lao động"}),
                    use_container_width=True)

# ------------------------- TAB 4: CẢNH BÁO RỦI RO ---------------------------
with tab4:
    st.subheader("M5 · Đánh giá rủi ro & Monte-Carlo VaR (Bài 7 + Bài 10)")
    scen_all = dict(SCENARIOS)
    s5, _ = cached_s5()
    scen_all["S5 Tối ưu cân bằng"] = s5
    pick = st.selectbox("Kịch bản cần soát rủi ro", list(scen_all.keys()), index=2,
                        key="risk_pick")
    sv = scen_all[pick]
    tr = simulate(sv)
    m = risk_assessment(sv, n_sims=200)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chỉ số an ninh mạng", f"{m['cyber']:.2f}", help="0 tốt – 2 xấu")
    c2.metric("Phụ thuộc công nghệ", f"{m['dependency']:.0%}",
              help="Tỷ trọng chi AI / (AI + H)")
    c3.metric("Phát thải tích lũy", f"{m['emission']:.2f}")
    c4.metric("GDP 2030 VaR 5%", f"{m['gdp_var5']:,.0f} nghìn tỷ",
              f"-{m['gdp_mean'] - m['gdp_var5']:,.0f} so với kỳ vọng")
    for f in risk_flags(m, tr.u.iloc[-1]):
        (st.warning if f.startswith("⚠️") else st.success)(f)

    st.caption("VaR 5%: phân vị 5% của GDP-2030 trên 200 mô phỏng nhiễu cầu "
               "log-chuẩn σ = 1,5%/năm — cùng tinh thần phân tích bất định Bài 10.")

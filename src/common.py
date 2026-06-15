# -*- coding: utf-8 -*-
"""Tiện ích dùng chung cho bộ bài tập AIDEOM-VN."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
for p in (OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "figure.autolayout": True,
})

REGIONS_VI = ["TD&MN phía Bắc", "ĐB sông Hồng", "BTB & DH miền Trung",
              "Tây Nguyên", "Đông Nam Bộ", "ĐB sông Cửu Long"]
REGIONS_CODE = ["NMM", "RRD", "NCC", "CH", "SE", "MD"]
SECTORS_VI = ["Nông-Lâm-Thủy sản", "CN chế biến chế tạo", "Xây dựng", "Khai khoáng",
              "Bán buôn-bán lẻ", "Tài chính-Ngân hàng", "Logistics-Vận tải",
              "CNTT-Truyền thông", "Giáo dục-Đào tạo", "Y tế"]


def load_macro():
    return pd.read_csv(DATA / "vietnam_macro_2020_2025.csv").sort_values("year").reset_index(drop=True)


def load_sectors():
    df = pd.read_csv(DATA / "vietnam_sectors_2024.csv")
    df["sector_name_vi"] = SECTORS_VI
    # Năng suất lao động (triệu VND/LĐ) suy ra từ tỷ trọng GDP và lao động:
    # GDP_i (tỷ VND) = share% * 11.511,9 nghìn tỷ ; NS = GDP_i / (L_i triệu người)
    gdp_2024_ty = 11511.9 * 1000.0
    df["productivity_million_VND"] = (df["gdp_share_2024_pct"] / 100.0 * gdp_2024_ty) / df["labor_million"]
    return df


def load_regions():
    df = pd.read_csv(DATA / "vietnam_regions_2024.csv")
    df["region_name_vi"] = REGIONS_VI
    return df


def save_summary(name, text):
    (OUT / f"{name}.txt").write_text(text, encoding="utf-8")
    print(text)


def savefig(name):
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close()
    print(f"  [figure] outputs/figures/{name}.png")

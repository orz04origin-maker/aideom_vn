# -*- coding: utf-8 -*-
"""M2 — Đánh giá mức độ sẵn sàng số & AI của 6 vùng (AIDEOM-VN).

Đầu vào : data/vietnam_regions_2024.csv
Đầu ra  : DataFrame xếp hạng vùng theo điểm TOPSIS (trọng số entropy)
Kỹ thuật: Bài 6 — TOPSIS + entropy weighting; gini_coefficient là tiêu chí chi phí.
"""
import numpy as np
import pandas as pd

from common import load_regions
from mcdm import topsis, entropy_weights

CRITERIA = ['grdp_per_capita_million_VND', 'fdi_registered_billion_USD',
            'digital_index_0_100', 'ai_readiness_0_100', 'trained_labor_pct',
            'rd_intensity_pct', 'internet_penetration_pct', 'gini_coef']
BENEFIT = np.array([True] * 7 + [False])


def readiness_ranking() -> pd.DataFrame:
    """Điểm sẵn sàng số/AI từng vùng — trọng số khách quan entropy."""
    reg = load_regions()
    X = reg[CRITERIA].to_numpy(float)
    w = entropy_weights(X)
    scores, _, _ = topsis(X, w, BENEFIT)
    out = pd.DataFrame({"vung": reg["region_name_vi"].tolist(),
                        "diem_TOPSIS": scores,
                        "digital_index": reg["digital_index_0_100"].to_numpy(),
                        "ai_readiness": reg["ai_readiness_0_100"].to_numpy()})
    return out.sort_values("diem_TOPSIS", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    print(readiness_ranking().round(4).to_string(index=False))

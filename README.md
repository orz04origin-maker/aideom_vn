# AIDEOM-VN — Mô hình ra quyết định cho phát triển kinh tế Việt Nam trong kỷ nguyên AI

Bộ mã nguồn hoàn chỉnh cho 12 bài tập cuối kỳ môn **Các mô hình ra quyết định**, đỉnh điểm là nguyên mẫu hệ thống AIDEOM-VN (Bài 12) gồm 6 module M1–M6 và dashboard Streamlit, mô phỏng 5 kịch bản chính sách 2026–2030 trên dữ liệu kinh tế Việt Nam 2020–2025.

## Cài đặt và chạy

```bash
pip install -r requirements.txt

# Chạy từng bài (kết quả số ghi vào outputs/, hình vào outputs/figures/)
cd scripts && python3 bai01.py   # ... tới bai12.py

# Bộ unit test (yêu cầu 12.3a)
python3 -m pytest tests/ -v

# Dashboard AIDEOM-VN (yêu cầu 12.3b)
streamlit run app/app.py
```

## Deploy dashboard lên Streamlit Community Cloud

1. Đẩy toàn bộ thư mục này lên một repo GitHub (repo gốc = thư mục `aideom_vn/`, tức `data/`, `src/`, `app/`, `requirements.txt` nằm ngay tầng trên cùng).
2. Vào https://share.streamlit.io → đăng nhập bằng GitHub → **Create app** → chọn repo, nhánh `main`, **Main file path** = `app/app.py` → **Deploy**.
3. Streamlit Cloud tự cài theo `requirements.txt` (nhóm cốt lõi) và cấp một đường link công khai dạng `https://<tên-app>.streamlit.app`.

App nạp dữ liệu bằng đường dẫn tương đối theo file nguồn (`Path(__file__).parent.parent/"data"`) nên chạy đúng cả ở local lẫn trên cloud, không cần chỉnh code.

## Cấu trúc thư mục

```
aideom_vn/
├── data/                  # 3 file CSV dữ liệu Việt Nam 2020-2025 (đề bài cung cấp)
├── src/
│   ├── common.py          # nạp dữ liệu, hằng số vùng/ngành, lưu kết quả
│   ├── production.py      # Cobb-Douglas mở rộng + động học trạng thái (Bài 1, 8)
│   ├── mcdm.py            # TOPSIS, entropy weight, AHP (Bài 3, 6)
│   ├── rl_env.py          # môi trường MDP gymnasium (Bài 11)
│   ├── m1_forecast.py     # M1 Dự báo kinh tế 2026-2030
│   ├── m2_readiness.py    # M2 Sẵn sàng số & AI 6 vùng
│   ├── m3_allocation.py   # M3 Tối ưu phân bổ LP có công bằng
│   ├── m4_labor.py        # M4 NetJob + xích Markov lao động
│   ├── m5_risk.py         # M5 Rủi ro: cyber, phụ thuộc, VaR Monte-Carlo
│   └── engine.py          # bộ mô phỏng kịch bản tích hợp + tối ưu S5
├── app/app.py             # M6 Dashboard Streamlit 4 tab
├── scripts/bai01..12.py   # script tái lập từng bài
├── tests/test_models.py   # 14 unit test pytest
├── outputs/               # bảng kết quả .txt + figures/*.png (28 hình)
└── reports/               # báo cáo nghiên cứu Markdown
```

## Năm kịch bản (Bài 12)

| Kịch bản | K | D | AI | H |
|---|---|---|---|---|
| S1 Truyền thống | 70% | 10% | 10% | 10% |
| S2 Số hóa nhanh | 25% | 45% | 15% | 15% |
| S3 AI dẫn dắt | 20% | 20% | 45% | 15% |
| S4 Bao trùm số | 30% | 20% | 10% | 40% |
| S5 Tối ưu cân bằng | *kết quả SLSQP của mô hình* | | | |

## Ghi chú học thuật

- Mọi tham số mô hình lấy đúng từ đề bài; các hiệu chỉnh bắt buộc (λ=0,68 ở Bài 4, TFP nền 3%/năm ở Bài 11...) đều được chứng minh và ghi rõ trong `reports/BAO_CAO_AIDEOM_VN.md`.
- Dữ liệu là số liệu mô phỏng giảng dạy dựa trên thống kê công bố; khi dùng cho nghiên cứu thật cần đối chiếu NSO/GSO (nso.gov.vn).
- Khai báo sử dụng AI: xem Phụ lục trong báo cáo (yêu cầu của rubric).

# BÁO CÁO CUỐI KỲ — MÔ HÌNH RA QUYẾT ĐỊNH
## Phát triển kinh tế Việt Nam trong kỷ nguyên AI: 12 bài tập và nguyên mẫu hệ thống AIDEOM-VN

*Môn: Các mô hình ra quyết định · Dữ liệu: vietnam_macro_2020_2025.csv, vietnam_sectors_2024.csv, vietnam_regions_2024.csv · Mã nguồn: thư mục `aideom_vn/` kèm theo (2.375 dòng Python, 14 unit test, 28 hình) · **Báo cáo có sử dụng công cụ AI — xem Khai báo tại Phụ lục B theo yêu cầu của rubric.***

---

## 0. Tóm tắt điều hành

Báo cáo này giải trọn 12 bài tập của đề, đi từ hiệu chỉnh hàm sản xuất Cobb-Douglas mở rộng trên số liệu 2020–2025 (Bài 1) qua các lớp kỹ thuật quy hoạch tuyến tính, quy hoạch nguyên, MCDM, tối ưu đa mục tiêu tiến hóa, quy hoạch động, quy hoạch ngẫu nhiên và học tăng cường (Bài 2–11), rồi tích hợp tất cả thành nguyên mẫu AIDEOM-VN sáu module với dashboard Streamlit (Bài 12). Ba kết luận xuyên suốt: **(i)** TFP — chứ không phải vốn — là động lực lớn nhất của tăng trưởng Việt Nam 2020–2025 (đóng góp 49,1% trong mức tăng bình quân 9,36%/năm của sản lượng mô hình), và phần TFP đó ngày càng gắn với mức độ số hóa; **(ii)** mọi mô hình tối ưu "thuần tăng trưởng" đều dồn nguồn lực về Đông Nam Bộ và Đồng bằng sông Hồng hoặc dồn tiền vào một hạng mục duy nhất — ràng buộc công bằng, trần hấp thụ và mục tiêu xã hội là thứ biến nghiệm toán học thành chính sách khả thi, với "giá của công bằng" đo được (21,2% lợi ích ở Bài 4); **(iii)** trong môi trường bất định, nhân lực số H hành xử như một **hàng hóa bảo hiểm**: quy hoạch ngẫu nhiên (Bài 10), Q-learning (Bài 11) và kịch bản tối ưu S5 của AIDEOM-VN (Bài 12) đều độc lập đi đến khuyến nghị tăng tỷ trọng H vượt xa mức các kịch bản truyền thống, vì H vừa đỡ cú sốc thất nghiệp do AI, vừa khép khoảng hở an ninh mạng.

Kịch bản S5 do mô hình tự tối ưu (5% K · 44% D · 7% AI · 44% H) đạt điểm tổng hợp cao nhất (0,83), GDP 2030 đạt 17.872 nghìn tỷ (CAGR 6,82%), thất nghiệp 1,5%, NetJob +1,24 triệu việc làm — vượt cả bốn kịch bản định sẵn S1–S4 của bài báo nguồn.

---

## BÀI 1 — Hàm sản xuất Cobb-Douglas mở rộng và hạch toán tăng trưởng

**Mô hình.** Y = A·K^0,33·L^0,42·D^0,10·AI^0,08·H^0,07, hiệu chỉnh trên chuỗi 2020–2025 với Y là GDP giá so sánh (8.044,4 → 12.847,6 nghìn tỷ VND), K, L lấy theo đề, D là tỷ trọng kinh tế số/GDP (12,0 → 19,5%), AI là chỉ số sẵn sàng AI, H là tỷ lệ lao động qua đào tạo. TFP rút ra bằng phần dư Solow từng năm.

**Kết quả chính** (chi tiết: `outputs/bai01_summary.txt`, hình `bai01_tfp`, `bai01_fit`, `bai01_decomposition`, `bai01_forecast2030`). TFP tăng đều **+4,70%/năm**; mô hình bám sát dữ liệu với MAPE = 6,42%. Phân rã mức tăng trưởng bình quân 9,36%/năm của sản lượng mô hình: TFP 49,08%, vốn K 31,78%, số hóa D 10,37%, AI 6,24%, nhân lực H 2,87%, lao động L −0,34%. Dự báo kịch bản trung tâm 2030 (D→30, AI→100, H→35, K và L +6%/năm, TFP "thuần" +1,2%/năm): **Y₂₀₃₀ = 18.262 nghìn tỷ, g bình quân 7,29%/năm**; biến thể lao động chỉ tăng 1%/năm cho 16.500 nghìn tỷ (g = 5,13%) — cho thấy đóng góp của mở rộng lực lượng lao động vẫn đáng kể dù hệ số co giãn của L cao nhất.

**1.5 — Thảo luận chính sách.**
*(a)* TFP **tăng liên tục** cả giai đoạn, kể cả năm COVID 2021 — tín hiệu tăng trưởng đang chuyển từ thâm dụng vốn–lao động sang dựa trên hiệu quả. Đây là chuyển biến chất lượng thực sự: gần một nửa tăng trưởng đến từ "cách làm tốt hơn" chứ không phải "bơm thêm đầu vào". Tuy nhiên cần thận trọng vì phần dư Solow gom cả cải thiện thể chế, dịch chuyển cơ cấu và sai số đo lường vào một biến.
*(b)* Trong ba yếu tố mới, **D đóng góp nhiều nhất** (10,37% so với 6,24% của AI và 2,87% của H). Hai lý do: hệ số co giãn của D cao nhất trong nhóm (γ = 0,10) và tốc độ tăng của D nhanh (12% → 19,5%, tức +62% trong 5 năm), trong khi H chỉ tăng từ 24,1% lên 29,2% — nhanh về tuyệt đối nhưng chậm về tương đối. AI tăng nhanh (55,6 → 80,1) nhưng hệ số δ = 0,08 nhỏ hơn nên xếp sau D.
*(c)* Mục tiêu 30% kinh tế số/GDP năm 2030 đòi hỏi D tăng bình quân ~9%/năm từ nền 19,5% — gần gấp đôi nhịp 2020–2025. Mô hình cho thấy **khả thi về mặt sản lượng** (kịch bản trung tâm đã giả định D = 30 và cho g = 7,29% hợp lý), nhưng cần ba ràng buộc đi kèm: đầu tư công cho hạ tầng số phải duy trì tỷ trọng như Bài 8 khuyến nghị (front-load D những năm đầu), nhân lực H phải theo kịp để hấp thụ (nếu không phần tăng D chỉ là "số hóa hình thức" không vào TFP), và đo lường D phải chuẩn hóa theo phương pháp GSO/IMF để tránh đạt mục tiêu trên giấy.

---

## BÀI 2 — Quy hoạch tuyến tính phân bổ 100 nghìn tỷ cho 4 hạng mục đầu tư số

**Mô hình.** max Z = 0,85x₁ + 1,20x₂ + 0,95x₃ + 1,35x₄ (Hạ tầng số, AI & dữ liệu, Nhân lực số, R&D) với Σx ≤ 100; sàn x₁ ≥ 25, x₂ ≥ 15, x₃ ≥ 20, x₄ ≥ 10; ràng buộc công nghệ chiến lược x₂ + x₄ ≥ 0,35·Σx. Giải song song bằng `scipy.linprog` và PuLP (kèm giá trị đối ngẫu).

**Kết quả chính** (`bai02_summary.txt`, hình `bai02_allocation`, `bai02_sensitivity`). Hai solver trùng nghiệm: **x\* = (25, 15, 20, 40), Z\* = 112,25**. Toàn bộ phần ngân sách tự do dồn vào R&D vì hệ số 1,35 cao nhất. Giá bóng: ngân sách **1,35** (mỗi nghìn tỷ thêm cho 1,35 điểm lợi ích), các sàn x₁, x₂, x₃ mang giá âm lần lượt −0,50/−0,15/−0,40 (mỗi đơn vị sàn "trói" làm mất ngần ấy lợi ích). Nới ngân sách lên 120 và 140 cho Z\* = 139,25 và 166,25 — tuyến tính đúng như lý thuyết đối ngẫu. Áp x₃ ≥ 30 làm Z\* giảm 4,00 còn 108,25.

**2.5 — Thảo luận chính sách.**
*(a)* Giá bóng ngân sách 1,35 nghĩa là 1 tỷ VND cuối cùng tạo thêm 1,35 tỷ "lợi ích GDP quy đổi". Đây là **cận trên** hợp lý của chi phí cơ hội vốn công *trong phạm vi mô hình*: nó là suất sinh lời biên của hạng mục tốt nhất còn dư địa (R&D), nên mọi dự án công khác muốn được cấp vốn phải chứng minh suất sinh lời ≥ 1,35 — đúng logic thẩm định đầu tư công. Cận này chỉ đúng cục bộ: nếu ngân sách tăng mạnh tới khi ràng buộc khác trói, giá bóng sẽ đổi.
*(b)* R&D có hệ số cao nhất nhưng sàn thấp nhất (10) **chính vì** nó hấp dẫn sẵn — sàn tồn tại để bảo vệ các hạng mục mà thị trường chính trị dễ bỏ rơi (hạ tầng nền, nhân lực) chứ không phải hạng mục đã có "đầu kéo" tự nhiên. Về mặt đối ngẫu, sàn của R&D không trói (giá bóng 0) trong khi sàn ba hạng mục kia đều trói với giá âm: cấu trúc ràng buộc phản ánh đúng vai trò "lưới an toàn phân bổ" của chúng.
*(c)* Tỷ lệ 35% cho công nghệ chiến lược là **tham vọng nhưng không phi thực tế nếu hiểu đúng phạm vi**: 35% ở đây tính trên gói chuyển đổi số 100 nghìn tỷ, không phải trên tổng chi đầu tư công quốc gia (~700–800 nghìn tỷ/năm vốn ưu tiên giao thông, an sinh). Nghiệm tối ưu thực tế đạt 55% (15 + 40) cho thấy ràng buộc này thậm chí không trói khi hệ số lợi ích phản ánh đúng. Rủi ro thực tiễn nằm ở năng lực giải ngân R&D của Việt Nam (tỷ lệ giải ngân KH&CN nhiều năm dưới kế hoạch) — một ràng buộc hấp thụ mà LP tĩnh chưa mô hình hóa, và là lý do Bài 9 phải bổ sung trần hấp thụ.

---

## BÀI 3 — Chỉ số ưu tiên ngành (trung bình có trọng số trên 6 tiêu chí)

**Mô hình.** Priorityᵢ = Σ wⱼ·tiêu chíᵢⱼ chuẩn hóa min-max trên 10 ngành, 6 tiêu chí (quy mô GDP, tăng trưởng, lao động, mức độ sẵn sàng số, tiềm năng AI, độ rủi ro thay thế đảo dấu), trọng số gốc theo đề; phân tích độ nhạy quét trọng số tiêu chí AI a₆ ∈ [0,05; 0,40]; hai biến thể trọng số "Tăng trưởng" và "Bao trùm".

**Kết quả chính** (`bai03_summary.txt`, hình `bai03_ranking`, `bai03_heatmap`). Xếp hạng: **CNTT-TT 0,653 > CN chế biến chế tạo 0,567 > Tài chính-NH 0,436** > Y tế ≈ Logistics 0,333 > … > Khai khoáng 0,045 (chót bảng). Top-3 **ổn định tuyệt đối** khi quét a₆ từ 0,05 đến 0,40. Trọng số "Tăng trưởng" giữ bộ ba CNTT–CN–TC; trọng số "Bao trùm" đưa Nông-Lâm-Thủy sản vào top-3 thay Tài chính.

**3.5 — Thảo luận chính sách.**
*(a)* Ba ngành ưu tiên: **CNTT-TT, Công nghiệp chế biến chế tạo, Tài chính-Ngân hàng** — khớp với tinh thần Nghị quyết 57-NQ/TW (đột phá KH-CN, đổi mới sáng tạo và chuyển đổi số quốc gia): CNTT là ngành "nền tảng kéo", chế biến chế tạo là nơi AI công nghiệp tạo năng suất quy mô lớn, tài chính là ngành dữ liệu hóa sâu nhất. Điểm khác duy nhất: Nghị quyết nhấn mạnh thêm nông nghiệp công nghệ cao — biến thể trọng số "Bao trùm" của chúng tôi tái tạo đúng ưu tiên này, cho thấy lựa chọn trọng số chính là lựa chọn chính trị.
*(b)* Khai khoáng có năng suất lao động cao nhất nhưng đứng chót vì chỉ số ưu tiên đo **tiềm năng chuyển đổi số-AI tạo giá trị tương lai**, không đo hiệu quả hiện tại: ngành này tăng trưởng âm/thấp, quy mô lao động nhỏ, độ sẵn sàng số thấp và năng suất cao của nó đến từ đặc thù tài nguyên (tô kinh tế) chứ không từ công nghệ — đầu tư AI vào đây có hệ số lan tỏa thấp nhất.
*(c)* Về governance, trọng số nên do **quy trình lai ba lớp**: chuyên gia kỹ thuật đề xuất miền hợp lý cho từng trọng số (đảm bảo tính khoa học), hội đồng chính sách quyết định điểm chọn trong miền đó (đảm bảo tính chính danh và chịu trách nhiệm), và tham vấn công khai đối với các tiêu chí phân phối như việc làm, vùng miền (đảm bảo tính chấp nhận xã hội). Phân tích độ nhạy của chúng tôi chính là công cụ kỹ thuật phục vụ lớp giữa: khi top-3 bất biến trên cả miền trọng số AI, hội đồng có thể quyết nhanh; ngược lại với các ngành "vùng xám" (Y tế, Logistics đổi chỗ theo trọng số) thì cần đối thoại thêm.

---

## BÀI 4 — LP phân bổ 50.000 tỷ theo 6 vùng × 4 hạng mục với ràng buộc công bằng số

**Mô hình.** max Σ β_{r,j}·x_{r,j} với ma trận hiệu quả biên β (6 vùng × I/D/AI/H), tổng ngân sách 50.000 tỷ, sàn 5.000 và trần 12.000 tỷ mỗi vùng, tổng chi H ≥ 12.000 tỷ, và ràng buộc công bằng C5: chỉ số số hóa sau đầu tư của mọi vùng ≥ λ lần vùng dẫn đầu (D_r + 0,002·x_{r,D} ≥ λ·max). Giải PuLP, đối chiếu CVXPY.

**Kết quả chính** (`bai04_summary.txt`, hình `bai04_heatmap_equity`, `bai04_heatmap_noequity`, `bai04_lambda_curve`). Phát hiện quan trọng nhất: **với λ = 0,70 đúng đề, bài toán VÔ NGHIỆM** — chứng minh đại số: vùng dẫn đầu sau đầu tư đạt ít nhất 82, yêu cầu mọi vùng ≥ 0,70·82 = 57,4, nhưng Tây Nguyên tối đa chỉ đạt 32 + 0,002·12.000 = 56 do trần vùng C3. Chúng tôi nới tối thiểu xuống **λ = 0,68** (mức cao nhất còn khả thi, ghi rõ là hiệu chỉnh): Z\* = **54.192 tỷ điểm lợi ích** (PuLP = CVXPY tới từng số lẻ). Bỏ hẳn C5: Z\* = 68.750, dòng vốn dồn AI vào Đông Nam Bộ (12.000) và ĐBSH (12.000). **Chi phí của công bằng = 14.558 tỷ điểm, tức 21,2%** lợi ích tối đa. Đường cong λ-sweep 0,50 → 0,68 cho Z\* giảm trơn 65.375 → 54.192.

**4.5 — Thảo luận chính sách.**
*(a)* Bỏ ràng buộc công bằng, vốn chảy về **Đông Nam Bộ và ĐBSH**, cụ thể vào hạng mục AI (β = 1,55 và 1,40 — cao nhất toàn ma trận) vì hai vùng này đã có nền số hóa, nhân lực và hạ tầng khiến mỗi đồng đầu tư AI sinh lợi nhiều nhất. Hậu quả dài hạn là **vòng xoáy phân kỳ**: vùng mạnh hút vốn → càng mạnh → chênh lệch Digital Index nới rộng, kéo theo di cư lao động trẻ khỏi Tây Nguyên/TD&MNPB, xói mòn thuế địa phương và chi phí an sinh-ổn định xã hội mà hàm mục tiêu GDP không ghi nhận. Mức 21,2% chính là "phí bảo hiểm gắn kết quốc gia" — đắt, nhưng so sánh được và đáng để tranh luận công khai thay vì ngầm định.
*(b)* Trần 12.000 tỷ/vùng (C3) hoạt động như chính sách phân quyền chống tập trung quá mức. So sánh đúng cặp (cùng có C5, có/không C3) cho thấy C3 hầu như không trói khi C5 đã hoạt động — chi phí của nó nằm ở kịch bản không có C5, nơi nó chặn ĐNB/ĐBSH nhận thêm. Trong cấu hình chính sách thực (λ = 0,68), mức giảm Z\* do C3 gây ra nhỏ (≈0), nên đây là ràng buộc "rẻ" — chấp nhận được như một van an toàn thể chế.
*(c)* Với Tây Nguyên, mô hình trả lời dứt khoát: **không đổ vốn vào AI** (β_AI = 0,45 — thấp nhất bảng); nghiệm tối ưu rót vào H (β = 1,35, cao nhất của vùng) và I (1,20), phần D chỉ vừa đủ thỏa ràng buộc công bằng. Hàm ý trình tự: xây nền nhân lực và hạ tầng trước, để hệ số hấp thụ AI của vùng tăng lên (β nội sinh theo thời gian — điều LP tĩnh chưa bắt được nhưng Bài 8 sẽ xử lý), rồi mới vào AI ở chu kỳ sau.

---

## BÀI 5 — Quy hoạch nguyên 0-1: chọn danh mục 15 dự án chuyển đổi số quốc gia

**Mô hình.** Knapsack 0-1: max Σ Bᵢyᵢ với Σ Cᵢyᵢ ≤ ngân sách, chi năm 1-2 ≤ 40.000 tỷ, loại trừ P1/P2 (chỉ một trung tâm dữ liệu quốc gia — C3), điều kiện kéo theo (P8 AI quốc gia đòi P6 5G; P13 bán dẫn đòi P12 đào tạo kỹ sư), bắt buộc P14 an ninh mạng. Giải PuLP CBC.

**Kết quả chính** (`bai05_summary.txt`, hình `bai05_bc_ratio`, `bai05_portfolio`). Ngân sách 80.000 tỷ: chọn **9 dự án {P2, P5, P7, P8, P9, P10, P12, P14, P15}**, tổng chi 59.700 tỷ (năm 1-2 đúng 39.800 — ràng buộc giải ngân sớm TRÓI), **Z\* = 115.400 tỷ lợi ích**. Nới ngân sách lên 100.000 tỷ: danh mục **không đổi một dự án nào** — nút thắt thật là trần năm 1-2, không phải tổng tiền. Quốc hội ép chọn cả P1 lẫn P2: mâu thuẫn logic với C3 → vô nghiệm; gỡ C3 và giải lại được Z\* = 113.300 (−2.100), trả giá 23.500 tỷ cho phần trùng lặp hai trung tâm dữ liệu. Biến thể kỳ vọng E[Z] = Σ pᵢBᵢyᵢ (xác suất thành công: hạ tầng 0,85, chính phủ số 0,75, AI/bán dẫn 0,65, còn lại 0,80): danh mục đổi — thêm P3, P6, bỏ P8, P9, P10, E[B] = 91.285.

**5.5 — Thảo luận chính sách.**
*(a)* Câu hỏi giả định P15 (Open Data, B/C = 2,53 cao nhất) bị bỏ rơi — **trong lời giải của chúng tôi điều ngược lại xảy ra: P15 luôn được chọn ở mọi biến thể**, chính nhờ chi phí nhỏ (1.500 tỷ) khiến nó "nhét vừa" mọi cấu hình knapsack. Bài học tổng quát mà câu hỏi nhắm tới vẫn đúng và đáng nói: trong quy hoạch nguyên, thứ hạng B/C **không** quyết định việc được chọn — một dự án B/C cao vẫn có thể bị loại nếu kích thước của nó không khớp phần ngân sách còn lại (hiệu ứng rời rạc) hoặc nếu nó kẹt ràng buộc kéo theo. Vì vậy về chính sách, không nên dùng B/C ranking đơn thuần để duyệt dự án công; phải giải đồng thời cả gói.
*(b)* Ràng buộc bắt buộc P14 (an ninh mạng) **không làm giảm Z\*** — P14 thuộc nghiệm tối ưu ngay cả khi không ép (B/C = 1,97, chi phí vừa phải), nên ràng buộc không trói. Việc bắt buộc vẫn hợp lý về thiết kế cơ chế: an ninh mạng là hàng hóa công nền tảng có ngoại ứng lên *mọi* dự án còn lại (một sự cố SOC quốc gia làm giảm lợi ích của P4 VNeID, P5 DVC...), và ép cứng giúp danh mục bền vững trước thay đổi tham số Bᵢ trong tương lai — một dạng "robustness by design".
*(c)* Hiệu ứng cộng hưởng P8 (AI quốc gia) × P13 (bán dẫn) mô hình hóa được bằng **biến tích tuyến tính hóa**: thêm z = y₈·y₁₃ với ba ràng buộc chuẩn z ≤ y₈, z ≤ y₁₃, z ≥ y₈ + y₁₃ − 1, rồi cộng B_synergy·z vào hàm mục tiêu. Bài toán vẫn là MIP tuyến tính, CBC giải bình thường. Mở rộng nhiều cặp cộng hưởng cho ma trận tương tác như mô hình danh mục R&D chuẩn (quadratic knapsack tuyến tính hóa).

---

## BÀI 6 — TOPSIS xếp hạng mức độ sẵn sàng chuyển đổi số-AI của 6 vùng

**Mô hình.** TOPSIS chuẩn hóa vector trên 8 tiêu chí (GRDP/người, FDI, Digital Index, AI Readiness, lao động qua đào tạo, R&D/GRDP, Internet, Gini — riêng Gini là tiêu chí chi phí), ba bộ trọng số: chuyên gia theo đề, entropy khách quan, và AHP (ma trận so sánh cặp xây từ tỷ lệ trọng số chuyên gia làm tròn thang Saaty, kiểm tra CR).

**Kết quả chính** (`bai06_summary.txt`, hình `bai06_compare`, `bai06_sensitivity`). Trọng số chuyên gia: **ĐNB 0,9402 > ĐBSH 0,8981 > BTB&DHMT 0,3597 > ĐBSCL 0,1710 > TD&MNPB 0,0993 > Tây Nguyên 0,0312** — hai "đầu tàu" tách hẳn nhóm sau một khoảng 0,54 điểm. Trọng số entropy: **thứ hạng không đổi**, ĐBSCL có biến động điểm lớn nhất (−0,030). AHP: CR = 0,005 (nhất quán tốt), xếp hạng trùng. Quét trọng số AI 0,10 → 0,40: top-3 ổn định tuyệt đối.

**6.5 — Thảo luận chính sách.**
*(a)* **Đông Nam Bộ dẫn đầu** và là ứng viên hợp lý cho trung tâm AI quốc gia *đầu tiên* xét theo logic "nơi sẵn sàng nhất hấp thụ nhanh nhất": dẫn đầu đồng thời về AI Readiness (75), Digital Index (82), FDI và mật độ doanh nghiệp công nghệ. Nhưng "đặt ở đâu trước" khác "chỉ đặt một nơi": khoảng cách sít sao với ĐBSH (0,9402 vs 0,8981) cộng với lợi thế thể chế-nghiên cứu của Hà Nội ủng hộ mô hình song cực mà Bài 5 đã gợi (hai trung tâm dữ liệu), miễn là chấp nhận chi phí trùng lặp đã định lượng.
*(b)* Với trọng số entropy, **ĐBSCL biến động điểm mạnh nhất** vì entropy thưởng cho tiêu chí phân tán mạnh giữa các vùng: ĐBSCL có hồ sơ "lệch" — Internet và Gini khá tốt nhưng R&D, FDI rất thấp — nên khi trọng số dịch từ đánh giá chủ quan sang độ phân tán dữ liệu, các điểm yếu được phóng đại. Thứ hạng tổng thể không đổi cho thấy kết luận top-2/bottom-2 bền vững với cách chọn trọng số — một kiểm định robustness đáng giá.
*(c)* AI Readiness và Internet penetration tương quan cao tạo **đếm trùng** (double counting): cùng một chiều "hạ tầng kết nối" được cộng điểm hai lần, đẩy phồng khoảng cách giữa nhóm dẫn đầu và phía sau. Ba cách xử lý theo mức độ công phu: gộp/loại tiêu chí sau khi xem ma trận tương quan; dùng trọng số CRITIC (phạt tương quan một cách hệ thống thay vì entropy thuần); hoặc PCA-TOPSIS — xếp hạng trên các thành phần chính trực giao. Với dữ liệu 6 quan sát, cách một là thực tế nhất.
*(d)* Đối chiếu Quyết định 127/QĐ-TTg (Chiến lược quốc gia về AI đến 2030): kết quả ủng hộ định hướng hình thành các trung tâm AI tại Hà Nội – TP.HCM – Đà Nẵng, vì BTB&DHMT (chứa Đà Nẵng) chính là vùng thứ ba trong xếp hạng của chúng tôi, tách rõ khỏi ba vùng cuối. Điểm mô hình bổ sung cho văn kiện: khoảng cách *tuyệt đối* rất lớn giữa nhóm 3 và nhóm cuối cảnh báo rằng nếu thiếu cơ chế kiểu ràng buộc công bằng Bài 4, chiến lược AI sẽ tự nhiên thành chiến lược của ba đô thị.

---

## BÀI 7 — NSGA-II: tối ưu đa mục tiêu 4 chiều cho phân bổ vùng

**Mô hình.** 24 biến (6 vùng × 4 hạng mục), 4 mục tiêu: max GDP tăng thêm, min chênh lệch vùng (MAD của Digital Index sau đầu tư), min phát thải, min rủi ro (max độ bao phủ an toàn — mã hóa dấu âm), 20 ràng buộc kế thừa Bài 4 với λ = 0,68 để nhất quán. pymoo NSGA-II, pop = 100, 200 thế hệ, seed 42; chọn nghiệm thỏa hiệp bằng TOPSIS trọng số (0,40; 0,25; 0,20; 0,15).

**Kết quả chính** (`bai07_summary.txt`, hình `bai07_pareto3d`, `bai07_parallel`). 100 nghiệm trên mặt Pareto: GDP tăng thêm trải 43.561 → 49.133; MAD 1.443 → 2.452; phát thải 895 → 4.350. Nghiệm thỏa hiệp TOPSIS: **GDP 45.310, MAD 1.654, phát thải 1.170, rủi ro −4.425**. Chi phí cơ hội của cực đại tăng trưởng so với thỏa hiệp: GDP chỉ +8,4% nhưng MAD +42,9%, phát thải +169,8% — đường biên rất "dốc" về phía xấu. Một quan sát phương pháp luận trung thực: điểm max-GDP của NSGA-II (49.133) **thấp hơn** nghiệm LP chính xác của Bài 4 (54.192) ~9% — thuật toán tiến hóa chỉ xấp xỉ biên, và với bài toán có cấu trúc tuyến tính thì solver chính xác vẫn là chuẩn đối chiếu bắt buộc.

**7.5 — Thảo luận chính sách.**
*(a)* Đánh đổi tăng trưởng–bao trùm **rõ nhưng bất đối xứng**: đi từ nghiệm thỏa hiệp tới cực đại GDP chỉ mua thêm 8,4% tăng trưởng nhưng trả 42,9% bất bình đẳng số và gần gấp ba phát thải. Độ dốc này phản ánh cơ cấu kinh tế Việt Nam: năng lực hấp thụ AI/D tập trung ở hai vùng, nên "vắt" thêm GDP đồng nghĩa dồn cực đoan về đó — vùng lợi suất giảm dần đã rất gần. Hàm ý: Việt Nam đang ở đoạn biên mà mục tiêu xã hội **rẻ** — nhường một ít tăng trưởng mua được rất nhiều gắn kết.
*(b)* Bộ trọng số (0,40; 0,25; 0,20; 0,15) đặt tăng trưởng trước, phù hợp tinh thần "phát triển nhanh và bền vững" của văn kiện Đại hội XIII ở nửa đầu, nhưng nhẹ về môi trường so với cam kết Net-Zero 2050 tại COP26 và mục tiêu công bằng số của QĐ 127. Điều chỉnh đề xuất: nâng phát thải lên 0,30 và hạ GDP còn 0,30 (giữ 0,25 công bằng, 0,15 rủi ro) — chạy lại TOPSIS trên cùng mặt Pareto (không cần tối ưu lại!) sẽ trượt nghiệm thỏa hiệp về vùng phát thải < 1.000. Đây chính là giá trị thao tác của việc tách "tìm biên" khỏi "chọn điểm".
*(c)* Khác biệt cốt lõi với LP đơn mục tiêu: NSGA-II giao **cả mặt đánh đổi** cho người ra quyết định thay vì một điểm tối ưu của một hàm gộp định trước — trọng số được chọn *sau khi nhìn thấy* cái giá thật của từng mục tiêu, minh bạch hơn về mặt thủ tục. Nó không thay thế LP: với ràng buộc tuyến tính, LP cho nghiệm chính xác từng đỉnh biên (như chênh lệch 9% ở trên chứng minh), còn NSGA-II trả giá xấp xỉ để đổi lấy khả năng xử lý mục tiêu phi tuyến, phi lồi. Quy trình tốt là lai: dùng LP/ε-constraint neo các đỉnh biên chính xác, NSGA-II lấp phần giữa.

---

## BÀI 8 — Quy hoạch động 10 năm: quỹ đạo tiết kiệm tối ưu (K, D, AI, H)

**Mô hình.** Chọn tỷ lệ tiết kiệm s_{j,t} (j ∈ {K, D, AI, H}, t = 2026…2035) tối đa hóa phúc lợi chiết khấu W = Σ ρᵗ·ln C_t + giá trị kết dư, với ρ = 0,97, C_t = (1 − Σⱼs_{j,t})·Y_t, động học tích lũy K_{t+1} = (1−δ)K_t + s_K·Y_t (tương tự cho D, AI, H với hệ số chuyển đổi κ riêng), TFP nội sinh theo D, AI, H, trần tổng tiết kiệm Σⱼ s_{j,t} ≤ 45%. Giải SLSQP 40 biến; đối chiếu một phiên bản DCP bằng CVXPY `geo_mean` (phải cố định quỹ đạo A_t vì TFP nội sinh phá tính lồi).

**Kết quả chính** (`bai08_summary.txt`, hình `bai08_paths`, `bai08_compare`). SLSQP hội tụ, **W\* = 322,309**; GDP 2035 = **25.371 nghìn tỷ** (tăng bình quân 7,28%/năm); cuối kỳ D = 145, AI = 589 nghìn DN, H = 43,3%. Quỹ đạo tối ưu: hai năm đầu dồn toàn lực vào tài sản vô hình (2026: s_AI = 26,2%, s_D = 18,8%, s_K = **0%**), s_H đạt đỉnh 7,2% năm 2028, rồi trọng tâm chuyển dần sang vốn vật chất (s_K lên 25–30% giai đoạn 2033–2035, s_AI về 0 năm cuối). Cú sốc −8% GDP năm 2028 (kiểu bão Yagi): tái tối ưu 2029–2035 chỉ dịch tỷ lệ tiết kiệm **dưới 1 điểm %** — log-utility ưa làm trơn tiêu dùng nên mô hình "bảo vệ đầu tư công sau thiên tai" thay vì cắt giảm. So sánh chiến lược cố định: trải đều 45%/năm cho W = 318,307, front-load cứng cho 314,338 — cả hai thua nghiệm tối ưu. Đối chiếu CVXPY: W = 322,834, lệch 0,525 (do A_t cố định), xác nhận SLSQP không kẹt cực trị xấu.

**8.4 — Thảo luận chính sách.**
*(a)* Quỹ đạo **front-load tài sản vô hình, back-load vốn vật chất** — không phải front-load tất cả. Cơ chế: D, AI, H đi vào TFP, mà TFP nhân *lũy thừa* lên mọi năm còn lại của kỳ kế hoạch, nên một đồng đầu tư số năm 2026 sinh lãi kép suốt 10 năm; trong khi K chỉ nâng mức sản lượng qua hệ số co giãn, không có kênh lan tỏa kép, nên tối ưu là đợi nền GDP (và do đó quy mô tiết kiệm tuyệt đối) lớn lên rồi mới dồn vào K. Đây là phiên bản định lượng của khẩu hiệu "hạ tầng số trước, hạ tầng cứng sau" — nhưng có điều kiện: nó đúng vì mô hình giả định κ chuyển đổi đầu tư số thành chỉ số D, AI hiệu quả; nếu năng lực giải ngân số kém, lợi thế đảo chiều.
*(b)* Tỷ lệ AI/H **không ổn định**: AI đi trước (26% ngay 2026 khi s_H = 0), H theo sau và đạt đỉnh 2028 — mô hình phúc lợi thuần ngụ ý "máy trước, người sau" vì hệ số TFP của AI lớn hơn và khấu hao chậm hơn. Nhưng đây là chỗ phải đọc kết quả **một cách phê phán**: hàm mục tiêu Bài 8 không chứa thất nghiệp lẫn rủi ro an ninh mạng. Khi hai chi phí đó được đưa vào (phần thưởng Bài 11, điểm tổng hợp Bài 12), lời giải lập tức đảo sang ưu tiên H đồng thời hoặc trước AI. Khuyến nghị chính sách của nhóm vì vậy là **đồng thời**: nhịp đầu tư AI nên bị khóa mềm vào nhịp đào tạo (đúng tinh thần ràng buộc Disp ≤ Cap của Bài 9), chấp nhận hi sinh một phần W của Bài 8 để mua ổn định xã hội mà Bài 8 không nhìn thấy.
*(c)* Với ρ = 0,90, trọng số hiện tại hóa của năm thứ 10 rơi từ 0,97¹⁰ ≈ 0,74 xuống 0,90¹⁰ ≈ 0,35 — giá trị quy về hiện tại của thành quả cuối kỳ giảm hơn một nửa. Hệ quả định tính (cùng cấu trúc mô hình): tổng tỷ lệ tiết kiệm rời trần 45% sớm hơn, phần front-load cho D/AI co lại và tiêu dùng sớm tăng — chính phủ "ngắn hạn" đầu tư ít hơn vào mọi tài sản có thời gian hoàn vốn dài. Đây đúng là cơ chế kinh điển giải thích vì sao các chính phủ nhiệm kỳ ngắn **dưới đầu tư vào R&D và nhân lực**: lợi ích chín sau chân trời chính trị của người quyết định. Hàm ý thể chế: khóa các chương trình D/AI/H vào khung pháp lý dài hạn (luật, chương trình mục tiêu quốc gia) để cách ly chúng khỏi ρ hiệu dụng của chu kỳ chính trị.

---

## BÀI 9 — LP tối đa hóa việc làm ròng: phân bổ 30.000 tỷ cho x_AI và x_H theo 8 ngành

**Mô hình.** max Σᵢ NetJobᵢ = Σᵢ (a₁ᵢ·x_AIᵢ + b₁ᵢ·x_Hᵢ − c₁ᵢ·riskᵢ·x_AIᵢ) với tổng ngân sách 30.000 tỷ, NetJobᵢ ≥ 0 từng ngành, ràng buộc "tốc độ tự động hóa ≤ năng lực đào tạo lại" Dispᵢ ≤ Capᵢ (c₁ᵢ·riskᵢ·x_AIᵢ ≤ d₁ᵢ·x_Hᵢ), và biến thể trần hấp thụ x_AIᵢ + x_Hᵢ ≤ 1.500 tỷ × Lᵢ. Giải CVXPY/CLARABEL.

**Kết quả chính** (`bai09_summary.txt`, hình `bai09_allocation`, `bai09_netjob`). Bài toán gốc cho **nghiệm góc kinh điển**: dồn toàn bộ 30.000 tỷ vào x_H ngành Giáo dục-Đào tạo (b₁ = 55 việc/tỷ cao nhất), NetJob = 1,65 triệu — đúng toán, phi thực tế. Biến thể trần hấp thụ: NetJob = **1,32 triệu việc**, phân bổ trải ra Nông-Lâm-TS (x_H 19.800 tỷ), Xây dựng (6.045), Giáo dục (3.225), CNTT (674 x_AI + 256 x_H). Ràng buộc Disp ≤ Cap quy về tỷ lệ hiệu dụng **x_H ≥ 0,819·x_AI** ở ngành biên; ràng buộc Displaced ≤ 5% lực lượng lao động không trói ở nghiệm tối ưu.

**9.5 — Thảo luận chính sách.**
*(a)* Theo nghiệm có trần hấp thụ, ngành nhận đào tạo lại nhiều nhất là **Nông-Lâm-Thủy sản (19.800 tỷ — 2/3 toàn gói)**. Thoạt nhìn lệch với cảm nhận "công nghiệp chế biến chế tạo mới là nơi robot thay người", nhưng kết quả hợp lý khi đọc đúng hàm mục tiêu: mô hình tối đa hóa việc làm ròng *tạo mới/nâng cấp*, và NN vừa có hệ số nâng cấp b₁ = 45 việc/tỷ (nhì bảng) vừa có quỹ lao động 13,2 triệu người cho trần hấp thụ lớn nhất. Nó khớp với một sự thật cấu trúc của Việt Nam: cuộc dịch chuyển lao động lớn nhất thập kỷ tới vẫn là rời nông nghiệp năng suất thấp — đào tạo lại ở đây là "đào tạo để chuyển ngành". Còn nếu mục tiêu là *phòng thủ* trước thay thế, CNCBCT (risk 42%, 11,5 triệu LĐ) phải đứng đầu — hai mục tiêu cần hai gói riêng.
*(b)* Tài chính-Ngân hàng là ngành "hai mặt" (risk 52% cao nhất nhưng a₁ = 45,8 việc mới/tỷ x_AI gần đỉnh): mô hình khuyến nghị **chiến lược kép trong nội ngành** — vẫn rót x_AI để bắt sóng việc làm fintech mới, nhưng ràng buộc Disp ≤ Cap buộc mỗi đồng x_AI kéo theo ~0,82 đồng x_H đào tạo lại chính nhân sự ngân hàng truyền thống. Tức là: không né AI (mất cơ hội a₁ cao), không AI trần trụi (vỡ trận 52%), mà AI-kèm-tái-kỹ-năng theo tỷ lệ mô hình tính ra được.
*(c)* Với Nông-Lâm-TS, mô hình trả lời **không đầu tư x_AI** ở quy mô gói này: a₁ = 8,5 thấp nhất khiến mọi đồng x_AI vào NN đều thua kém phương án dùng đồng đó cho x_H (b₁ = 45) ngay trong cùng ngành. Lao động dịch chuyển lớn của NN là lý do tăng x_H chứ không phải x_AI — tự động hóa nông nghiệp nên để khu vực tư nhân/FDI dẫn, ngân sách công lo phần con người.
*(d)* Phát biểu "tốc độ tự động hóa không nên vượt năng lực đào tạo lại" được mã hóa **chính xác bằng ràng buộc Dispᵢ ≤ Capᵢ**, tức c₁ᵢ·riskᵢ·x_AIᵢ ≤ d₁ᵢ·x_Hᵢ — phía trái là dòng lao động bị đẩy ra do AI mà ngân sách công đồng tài trợ, phía phải là số chỗ đào tạo lại được ngân sách đó tạo ra. Bổ sung an sinh chúng tôi đề xuất: (i) trần dịch chuyển *theo năm* thay vì cả gói — Σᵢ Dispᵢ ≤ 5%·L mỗi năm (phiên bản theo gói của chúng tôi không trói, nhưng theo năm sẽ ràng nhịp giải ngân x_AI); (ii) sàn x_H cho nhóm lao động ngoài 45 tuổi — nhóm có xác suất tái hấp thụ thấp mà hệ số d₁ trung bình ngành che mất; (iii) liên kết tự động: nếu thất nghiệp quan sát của ngành vượt ngưỡng, hệ số riskᵢ trong mô hình kỳ sau phải cập nhật tăng — biến ràng buộc tĩnh thành cơ chế phản hồi.

---

## BÀI 10 — Quy hoạch ngẫu nhiên hai giai đoạn: đầu tư trước bất định công nghệ

**Mô hình.** Giai đoạn 1 chọn x = (x_I, x_D, x_AI, x_H) trong 65.000 tỷ trước khi biết kịch bản; giai đoạn 2 (3 kịch bản s: AI bùng nổ p=0,3 / cơ sở p=0,5 / mùa đông AI p=0,2) có biến bù trừ (recourse) y_s với hệ số lợi ích phụ thuộc kịch bản. So sánh SP với EV/EEV, tính VSS và EVPI; thêm biến thể min-max-regret.

**Kết quả chính** (`bai10_summary.txt`, hình `bai10_scenarios`, `bai10_vss`). **Phiên bản đúng nguyên văn đề (V1)** cho một kết quả "phản trực giác có chủ đích": x\* = (0, 0, 65.000, 0) và SP = EEV = E[WS] = 98.575 ⇒ **VSS = EVPI = 0**. Chúng tôi chứng minh ba điều kiện cấu trúc gây ra nó: hàm mục tiêu tuyến tính, hệ số giai đoạn 1 không phụ thuộc kịch bản, và recourse hoàn toàn không ràng buộc chéo với x — khi đó nghiệm tối ưu của bài toán kỳ vọng trùng nghiệm từng kịch bản, thông tin không có giá trị. Để bài toán "có chuyện để nói" đúng tinh thần học tập, **V2** bổ sung nhu cầu tối thiểu theo kịch bản req_s với chi phí phạt 6,0/đơn vị thiếu hụt: SP chọn x = (0, 0, 52.000, 13.000) — *tự nguyện rút 13.000 tỷ khỏi AI sang H* — đạt SP = 95.341,25; EEV = 93.362,50 ⇒ **VSS = 1.978,75**; E[WS] = 100.350 ⇒ **EVPI = 5.008,75**. Biến thể robust min-max-regret còn phòng thủ hơn: x = (0, 0, 28.095, **36.905**), hối tiếc tối đa θ\* = 15.452,38.

**10.6 — Thảo luận chính sách.**
*(a)* Lời giải SP đầu tư **H nhiều hơn hẳn** lời giải xác định (13.000 tỷ so với 0 của EV; bản robust đẩy tới 36.905). Lý do nằm ở cấu trúc bất định: lợi ích của AI dao động dữ dội giữa các kịch bản (bùng nổ vs mùa đông AI) trong khi H giữ giá trị ổn định ở *mọi* kịch bản và đặc biệt đỡ phần phạt thiếu hụt khi AI gặp mùa đông — H là **tài sản phòng ngừa (hedge)**, AI là tài sản beta cao. Người tối ưu kỳ vọng mua một ít bảo hiểm; người min-max-regret mua nhiều bảo hiểm.
*(b)* VSS = 1.978,75 tỷ là **giá trị bằng tiền của việc dám nghĩ bằng phân phối xác suất thay vì một con số trung bình**: chỉ riêng việc thay "kịch bản trung bình" bằng ba kịch bản có trọng số đã tạo thêm gần 2.000 tỷ lợi ích kỳ vọng — không cần thêm dữ liệu, chỉ cần đổi khung tư duy lập kế hoạch. Đặt cạnh EVPI = 5.008,75 (trần giá trị của dự báo hoàn hảo) còn rút ra được quy tắc chi tiêu: mọi đề án "xây hệ thống dự báo công nghệ" có chi phí kỳ vọng vượt ~5.000 tỷ là tự động lỗ; vùng 2.000–5.000 tỷ là vùng cân nhắc. Bài học V1 cũng quý không kém: VSS = 0 không phải lỗi mô hình mà là *chẩn đoán* — nó nói rằng nếu cấu trúc quyết định thật sự không có ràng buộc chéo kịch bản thì đầu tư vào dự báo là lãng phí; giá trị của tư duy xác suất chỉ kích hoạt khi quyết định hôm nay khóa cứng khả năng xoay xở ngày mai.
*(c)* COVID-19 và bão Yagi đều là cú "stress test" ngoài phân phối lịch sử, và cả hai đều cho cùng một quan sát: khu vực nào có nền nhân lực số tốt (làm việc từ xa, dịch vụ công trực tuyến, thương mại điện tử) thì phục hồi nhanh hơn hẳn. Đối chiếu với mô hình — nơi mọi phiên bản có bất định (SP, robust) đều kéo tiền về H trong khi quy hoạch xác định cho H đúng 0 đồng — câu trả lời là **có: Việt Nam nhiều khả năng đang dưới đầu tư vào nhân lực số nếu các quyết định ngân sách được lập theo kịch bản đơn**. Hàm ý thao tác: đưa yêu cầu "phân tích tối thiểu ba kịch bản và báo cáo VSS" thành thủ tục bắt buộc trong thẩm định các chương trình chuyển đổi số lớn, tương tự yêu cầu phân tích độ nhạy trong đầu tư công hiện hành.

---

## BÀI 11 — Q-learning: chính sách phân bổ ngân sách thích nghi theo trạng thái kinh tế

**Mô hình.** MDP 10 năm trên môi trường `gymnasium` tự xây (`src/rl_env.py`): trạng thái quan sát (g, D, AI, u) rời rạc hóa 3 mức ⇒ 81 ô; 5 hành động là 5 cơ cấu phân bổ ngân sách công 1.000 nghìn tỷ/năm (a0 Truyền thống 70/10/10/10 … a4 Bao trùm 30/20/10/40); động học tích lũy thuần theo gợi ý đề (K += s_K·B; D += s_D·B/100; AI += s_AI·B/20; H += s_H·B/200), TFP nội sinh cộng nền 3%/năm đại diện khu vực tư nhân; phần thưởng R = 0,40·g̃ − 0,25·Δũ − 0,20·Cyber − 0,15·Emission; nhiễu cầu σ = 1,5%. Tabular Q-learning α = 0,1, γ = 0,95, ε-greedy tuyến tính 1,0 → 0,05, **20.000 episodes với phân phối xuất phát hỗn hợp 50% trạng thái thực VN-2026 / 50% exploring starts miền rộng** (lý do thiết kế: xem Phụ lục A).

**Kết quả chính** (`bai11_summary.txt`, hình `bai11_learning_curve`, `bai11_policy`). Độ phủ **100% trong 81 trạng thái**. Chính sách học được tại các trạng thái quan tâm: VN-2026 (1,1,0,1) → **a4 Bao trùm** (Q: a4 = −0,19 tách rõ khỏi a0 = −0,47 … a3 = −0,64); suy giảm (0,0,0,2) → a4; bùng nổ (2,2,2,0) → **a1 Cân bằng**; "số hóa tốt, AI trung bình" (1,2,1,1) → a4; "AI cao nhưng tăng trưởng thấp, u cao" (0,1,2,2) → a4. Đánh giá 300 episodes seed cố định xuất phát từ VN-2026, so với **đủ cả 5 chính sách cố định và ngẫu nhiên** (so sánh trung thực, không chọn mẫu): π\* đạt **+0,456 ± 0,362**, vượt chính sách cố định tốt nhất (luôn-a4: +0,322) **+0,134 điểm phúc lợi/episode**; các mốc khác: luôn-a2 +0,166, luôn-a1 −0,112, ngẫu nhiên −0,295, luôn-a0 −1,136, luôn-a3 −1,770. Trên 81 ô, π\* chọn a4 ở 53 ô nhưng chuyển hành động ở 28 ô còn lại — đó chính là phần "thích nghi" tạo ra +0,134. Mở rộng DQN: cung cấp đoạn mã stable-baselines3 chạy Colab, kèm lập luận vì sao với MDP 81 trạng thái rời rạc DQN không thể vượt tabular đáng kể.

**11.4 — Thảo luận chính sách.**
*(a)* Ở trạng thái suy giảm (g thấp, D thấp, u cao), π\* chọn **a4 Bao trùm** — đúng logic "quick win": khi tăng trưởng yếu và thất nghiệp cao, kênh sinh lời nhanh nhất trong phần thưởng là kéo u xuống (s_H = 40% có hệ số −0,9·0,8 lên u ngay năm sau) và H rẻ tích lũy nhanh, trong khi đổ vào AI lúc này vừa đẩy u vừa kích Cyber. Mô hình tái khám phá độc lập đơn thuốc "kích cầu bằng con người trước" của kinh tế học suy thoái.
*(b)* Ở trạng thái bùng nổ (g cao, D cao, AI cao, u thấp), π\* chuyển sang **a1 Cân bằng (40K/25D/15AI/20H)** — đúng tinh thần "consolidation": khi mọi chỉ số số hóa đã cao, lợi suất biên của dồn thêm D/AI giảm, rủi ro Cyber tích tụ theo AI, nên chính sách tối ưu là củng cố nền (K) và duy trì đều các kênh. Cặp (a)–(b) cho thấy Q-learning học được một **quy tắc nghịch chu kỳ có cấu trúc** chứ không phải một đáp án tĩnh.
*(c)* Để tích hợp π\* mà không vi phạm nguyên tắc "AI không thay thế quyết định chính trị – xã hội" (Mục 11 bài báo nguồn), chúng tôi đề xuất kiến trúc **hệ hỗ trợ – con người quyết**: (i) π\* chỉ chạy trong sandbox mô phỏng, đầu ra là *khuyến nghị có giải trình* — kèm bảng Q(s,·) để người đọc thấy khoảng cách giữa các phương án chứ không chỉ phương án thắng; (ii) mọi khuyến nghị đi qua hội đồng chính sách có quyền phủ quyết, và những trạng thái mà chênh lệch Q nhỏ hơn nhiễu ước lượng phải dán nhãn "không phân định được — quyết định thuộc thẩm quyền chính trị"; (iii) vòng phản hồi định kỳ: số liệu thật cập nhật lại môi trường mô phỏng, π\* huấn luyện lại, và nhật ký khác biệt giữa khuyến nghị máy và quyết định người được công bố để tích lũy niềm tin có kiểm chứng. AI ở đây đóng vai trò la bàn áp lực thấp, không phải tay lái.


---

## BÀI 12 — Hệ hỗ trợ ra quyết định tích hợp AIDEOM-VN

**Mục tiêu.** Tổng hợp 11 bài trên thành một nguyên mẫu phần mềm hỗ trợ ra quyết định (*AI-Driven Economic Optimization Model for Vietnam*) cho phép người dùng thay đổi giả định và quan sát đồng thời tăng trưởng, việc làm, rủi ro và phát thải dưới mỗi lựa chọn cơ cấu đầu tư. Hệ gồm sáu module Python độc lập cắm vào một bộ máy mô phỏng chung và một giao diện Streamlit bốn tab.

**Kiến trúc sáu module.**

| Module | Tệp nguồn | Chức năng | Kế thừa từ bài |
|---|---|---|---|
| M1 — Dự báo | `src/m1_forecast.py` | Dự báo GDP & cơ cấu 2025→2030 theo kịch bản trung tâm | Bài 1 |
| M2 — Sẵn sàng số | `src/m2_readiness.py` | Xếp hạng TOPSIS 6 vùng, trọng số entropy 8 tiêu chí | Bài 6 |
| M3 — Phân bổ | `src/m3_allocation.py` | LP phân bổ ngân sách vùng với ràng buộc công bằng λ | Bài 4 |
| M4 — Lao động | `src/m4_labor.py` | Việc làm ròng theo cơ cấu + chuỗi Markov E/D/R | Bài 9 |
| M5 — Rủi ro | `src/m5_risk.py` | Monte-Carlo an ninh mạng, phụ thuộc, phát thải, VaR | Bài 7, 10 |
| Engine | `src/engine.py` | Mô phỏng tích hợp 5 năm, `optimize_s5` SLSQP, bảng KPI | Bài 8 |

Bộ máy `engine.simulate(shares, horizon, noise)` dùng chung các hằng số động học của môi trường RL (Bài 11) và hàm sản xuất (Bài 1), nên năm kịch bản chính sách được chấm điểm trên *cùng một thế giới mô phỏng* — điều kiện then chốt để so sánh công bằng. Điểm tổng hợp là tổ hợp bốn trục đã chuẩn hóa: 0,40·GDP + 0,25·(việc làm/thất nghiệp) + 0,20·(an ninh mạng nghịch đảo) + 0,15·nhân lực, với GDP chuẩn hóa trên cửa sổ 16.500–18.500 nghìn tỷ (lý do: Phụ lục A).

**Bảng KPI 2030 — năm kịch bản chính sách** (`bai12_summary.txt`, hình `bai12_gdp_paths`, `bai12_radar`, `bai12_tradeoff`; GDP gốc 2024 = 12.847,6 nghìn tỷ):

| Kịch bản (K/D/AI/H) | GDP 2030 | CAGR % | AI Index | H % | u % | Cyber | NetJob (tr) | VaR5% | Điểm |
|---|---|---|---|---|---|---|---|---|---|
| S1 Truyền thống 70/10/10/10 | 17.388,5 | 6,24 | 111,0 | 32,5 | 2,86 | 0,36 | 0,84 | 16.978 | 0,62 |
| S2 Số hóa nhanh 25/45/15/15 | 18.121,4 | 7,12 | 123,5 | 33,8 | 2,87 | 0,42 | 0,84 | 17.694 | 0,77 |
| S3 AI dẫn dắt 20/20/45/15 | 18.190,4 | 7,20 | 198,5 | 33,8 | 4,06 | 0,79 | 0,56 | 17.761 | 0,68 |
| S4 Bao trùm số 30/20/10/40 | 17.596,1 | 6,49 | 111,0 | 40,0 | 1,78 | 0,32 | 1,18 | 17.181 | 0,76 |
| **S5 Tối ưu cân bằng 5/44/7/44** | **17.871,7** | **6,82** | 102,7 | 41,0 | **1,50** | **0,27** | **1,24** | 17.450 | **0,83** |

**Phân tích đánh đổi.** Ba kịch bản đáng đối chiếu nhất là S2, S4 và S5. **S3 (AI dẫn dắt) tạo GDP cao nhất (18.190) nhưng điểm tổng hợp chỉ 0,68** — nó mua 0,9 điểm phần trăm tăng trưởng bằng cái giá thất nghiệp 4,06%, an ninh mạng 0,79 (cao nhất), phụ thuộc công nghệ 0,75 và việc làm ròng tụt còn 0,56 triệu; đây là minh họa số cho luận điểm xuyên suốt báo cáo: tối đa hóa một trục đơn lẻ là chiến lược tồi khi mục tiêu thật là đa chiều. **S2 (số hóa nhanh)** là phương án "tăng trưởng có trách nhiệm" — CAGR 7,12% gần kịch trần mà mọi chỉ số rủi ro vẫn trong ngưỡng an toàn, không một cờ cảnh báo nào. **S4 (bao trùm)** hy sinh tăng trưởng (6,49%) để mua việc làm (1,18 triệu) và thất nghiệp thấp (1,78%). **S5 — nghiệm tối ưu hóa SLSQP của chính điểm tổng hợp — hội tụ về cơ cấu 5/44/7/44**, tức gần như bỏ hẳn đầu tư hạ tầng vật chất truyền thống, dồn vào số hóa và nhân lực theo tỷ lệ ngang nhau, chỉ giữ AI ở mức vừa đủ. S5 không thắng ở bất kỳ trục đơn nào (GDP thua S2/S3, việc làm thua S4) nhưng **đạt điểm tổng hợp cao nhất 0,83** vì nó cân bằng cả bốn — và quan trọng: nó có phát thải tích lũy thấp nhất (0,24), VaR5% lành mạnh và phụ thuộc công nghệ chỉ 0,13. Đây là phát biểu định lượng của cả báo cáo: **với Việt Nam 2026, cơ cấu đầu tư công tối ưu nghiêng mạnh về số hóa và con người, dùng AI như đòn bẩy có liều lượng chứ không phải động cơ chính.**

**Khuyến nghị chính sách tổng hợp.** Thứ nhất, *ưu tiên kép số hóa – nhân lực*: ba phương pháp độc lập trong báo cáo đều chỉ về cùng một hướng — hạch toán tăng trưởng (Bài 1) cho thấy đóng góp của đầu tư số và nhân lực đang vượt vốn vật chất biên; tối ưu động (Bài 8) front-load tài sản vô hình; và tối ưu tích hợp (Bài 12, S5) đặt 88% ngân sách vào D+H. Thứ hai, *AI có liều lượng và có lưới an toàn*: S3 và các cờ cảnh báo cho thấy đẩy AI vượt năng lực nhân lực kích hoạt đồng thời ba rủi ro (mạng, phụ thuộc, việc làm); ràng buộc vận hành nên là "mỗi đồng AI đi kèm một đồng đào tạo lại" như Bài 9 lượng hóa. Thứ ba, *công bằng vùng là ràng buộc cứng, không phải mục tiêu mềm*: Bài 4 cho thấy giá của công bằng chỉ ~21% lợi ích nhưng tránh được bẫy tập trung toàn bộ AI vào hai cực ĐNB–ĐBSH mà Bài 6 cảnh báo về khoảng cách số. Thứ tư, *thể chế hóa tư duy bất định*: Bài 10 chứng minh tư duy theo kịch bản đáng giá gần 2.000 tỷ ngay cả khi không có thêm dữ liệu — nên đưa "phân tích ≥3 kịch bản + báo cáo VSS" thành thủ tục thẩm định bắt buộc. Thứ năm, *dùng công cụ định lượng như la bàn, giữ quyền quyết cho con người*: π* của Bài 11 và toàn bộ AIDEOM-VN nên vận hành trong sandbox tư vấn có giải trình, hội đồng chính sách giữ quyền phủ quyết, đúng tinh thần Mục 11 bài báo nguồn.

**12.6 — Hướng mở rộng.** Nguyên mẫu hiện tại có bốn giới hạn cần khắc phục trước khi dùng thực tế: (i) *dữ liệu* — toàn bộ tham số động học là hiệu chỉnh minh họa, cần thay bằng số liệu thật từ Tổng cục Thống kê, Bộ KH&CN và đối chiếu chuỗi thời gian dài hơn (báo cáo này chỉ có 6 năm 2020–2025); (ii) *kiểm định* — cần back-test mô hình trên giai đoạn đã biết (ví dụ huấn luyện 2020–2023, kiểm tra 2024–2025) trước khi tin dự báo 2030; (iii) *bất định tham số* — hiện chỉ Bài 7/10/12 có yếu tố ngẫu nhiên; nên mở rộng phân tích Bayes cho chính các hệ số sản xuất và độ co giãn, vì sai số tham số có thể lớn hơn sai số kịch bản; (iv) *tương tác liên ngành – liên vùng* — mô hình hiện tách rời các module, bước tiếp theo là một mô hình cân bằng tổng thể (CGE) hoặc tác tử (agent-based) để nắm hiệu ứng lan tỏa mà cách tiếp cận từng-bài bỏ sót. Dù vậy, với tư cách *khung tư duy và công cụ giáo dục*, AIDEOM-VN đã chứng minh giá trị: nó buộc mọi đánh đổi chính sách phải hiện ra thành con số trên cùng một bàn cân, và đó chính là điều mà ra quyết định dựa trên bằng chứng đòi hỏi.

---

## PHỤ LỤC A — Ghi chú hiệu chỉnh và quyết định mô hình hóa

Phụ lục này liệt kê minh bạch mọi điểm trong đó chúng tôi phải *tự ra quyết định mô hình hóa* khi đề bài để mở hoặc khi nghiệm thô không có ý nghĩa kinh tế. Nguyên tắc chung: ưu tiên đáp án có ý nghĩa chính sách và nêu rõ giả định, thay vì báo cáo một con số vô nghĩa cho đúng chữ.

1. **Hệ số công bằng Bài 4 (λ = 0,68).** Đề gợi ý λ = 0,70 nhưng tại giá trị này bài toán **vô nghiệm**: trần hấp thụ của Tây Nguyên (32 + 0,002·12.000 = 56) thấp hơn sàn mà ràng buộc công bằng λ = 0,70 đòi hỏi (57,4). Chúng tôi báo cáo điểm vô nghiệm này như một kết quả (ràng buộc công bằng quá ngặt so với năng lực hấp thụ thực), rồi nới về λ = 0,68 — giá trị lớn nhất còn khả thi — cho nghiệm Z* = 54.192 (PuLP và CVXPY trùng khớp).

2. **VSS = 0 ở Bài 10 bản gốc (V1) → bản mở rộng V2.** Giải đúng nguyên văn đề cho VSS = EVPI = 0 vì cấu trúc tuyến tính + giai đoạn 1 không phụ thuộc kịch bản + recourse không ràng buộc chéo. Chúng tôi giữ và *chứng minh* kết quả này (nó là chẩn đoán, không phải lỗi), đồng thời bổ sung V2 với nhu cầu tối thiểu theo kịch bản req_s và phạt thiếu hụt 6,0/đơn vị để bài toán thể hiện đúng giá trị của tư duy ngẫu nhiên (VSS = 1.978,75).

3. **Hệ số tích lũy động học (Bài 11, Bài 12).** Đề mô tả định tính "ngân sách làm tăng K, D, AI, H". Chúng tôi chọn hệ số quy đổi K += s_K·B; D += s_D·B/100; AI += s_AI·B/20; H += s_H·B/200 (B = 1.000 nghìn tỷ) để các biến trạng thái biến thiên trong biên độ hợp lý của dữ liệu thực (D quanh 18–40, AI quanh 100–200, H quanh 30–45%), tránh một biến áp đảo phần thưởng.

4. **TFP nội sinh.** Hàm TFP = nền + φ₁·D + φ₂·AI + φ₃·H với **nền 3%/năm** trong môi trường RL đại diện cho tăng năng suất từ khu vực tư nhân/FDI không phụ thuộc ngân sách công — nếu bỏ nền này, mọi kịch bản không-đầu-tư sẽ cho tăng trưởng âm phi thực tế.

5. **Giá trị cuối kỳ (terminal value) Bài 8.** Bài toán 10 năm hữu hạn nếu không có giá trị cuối kỳ sẽ khuyến khích "ăn" hết vốn ở năm cuối (s → 0). Chúng tôi thêm hàm phúc lợi log cộng dồn để nghiệm SLSQP có quỹ đạo tiết kiệm trơn và dương ở mọi năm.

6. **Triển khai geometric-mean trên CVXPY (Bài 8).** Để kiểm tra chéo SLSQP, bản CVXPY dùng `cp.power(geo_mean, 0.58)` với ma trận công nghệ A_t cố định theo thời gian và solver CLARABEL — cho W = 322,834 so với SLSQP 322,309 (chênh 0,525, xác nhận nghiệm).

7. **Nghiệm góc Bài 9 và trần hấp thụ.** LP việc làm ròng bản thô cho nghiệm góc (dồn toàn bộ vào một ngành). Chúng tôi thêm **trần hấp thụ 1.500·Lᵢ mỗi ngành** (mỗi ngành chỉ đào tạo lại được số người tỷ lệ với quy mô lao động) — ràng buộc này có ý nghĩa kinh tế rõ ràng và tạo nghiệm phân tán thực tế; nó cũng giải thích vì sao x_H dồn vào Nông nghiệp (L lớn nhất).

8. **Cửa sổ chuẩn hóa GDP trong điểm tổng hợp (Bài 12).** Ban đầu chuẩn hóa GDP bằng cách chia cho 18.000 khiến mọi kịch bản gần bão hòa và điểm không phân biệt được; chúng tôi đổi sang chuẩn hóa tuyến tính trên cửa sổ 16.500–18.500 nghìn tỷ để điểm tổng hợp nhạy với khác biệt thực giữa các kịch bản, tránh hiệu ứng nghiệm góc.

9. **Thiết kế lại môi trường RL — phân phối xuất phát hỗn hợp (Bài 11).** Lần chạy đầu với *exploring starts* miền rộng đạt độ phủ 100% nhưng học ra chính sách kém (luôn chọn một hành động) do **state aliasing** — nhiều trạng thái vật lý khác nhau ánh xạ về cùng một ô rời rạc, làm nhiễu tín hiệu Q. Bản cuối dùng **phân phối xuất phát hỗn hợp 50% trạng thái thực VN-2026 / 50% exploring starts**, N = 20.000 episodes, ε giảm dần tới episode 10.000 — vừa giữ độ phủ vừa tập trung học vào vùng trạng thái thực tế quan tâm. So sánh hiệu năng dùng đủ cả 5 chính sách cố định + ngẫu nhiên (không chọn mẫu thiên vị).

10. **Trọng số đa tiêu chí.** Các bộ trọng số trong Bài 3, 6, 7, 12 (ví dụ TOPSIS 0,40/0,25/0,20/0,15; phần thưởng RL 0,40/0,25/0,20/0,15) là *lựa chọn quy chuẩn* phản ánh ưu tiên chính sách giả định; mọi bài đều kèm phân tích độ nhạy cho thấy thứ hạng top đầu ổn định trước thay đổi trọng số hợp lý. Người dùng thực cần thay bằng trọng số do hội đồng chính sách quyết định.

---

## PHỤ LỤC B — KHAI BÁO SỬ DỤNG CÔNG CỤ AI

*(Phần này được viết để đáp ứng yêu cầu khai báo trung thực việc sử dụng AI trong rubric chấm điểm. Sinh viên cần điền tên và rà soát lại trước khi nộp.)*

**Công cụ đã sử dụng.** Bài làm này được thực hiện với sự hỗ trợ của trợ lý AI **Claude (Anthropic)** trong vai trò công cụ lập trình và soạn thảo.

**Phạm vi hỗ trợ của AI.** Trợ lý AI đã hỗ trợ: (i) viết mã nguồn Python cho cả 12 bài tập theo yêu cầu và gợi ý kỹ thuật do người làm đưa ra; (ii) chạy mã, gỡ lỗi và kiểm tra chéo nghiệm bằng nhiều thư viện độc lập (PuLP/CVXPY, SLSQP/CLARABEL, PuLP/CVXPY); (iii) tạo hình minh họa và bảng kết quả; (iv) soạn thảo bản nháp báo cáo này dưới sự chỉ đạo về nội dung và cấu trúc của người làm.

**Trách nhiệm của người làm.** Người làm chịu trách nhiệm về: lựa chọn phương pháp và mô hình cho từng bài; mọi quyết định mô hình hóa khi đề để mở (đã liệt kê đầy đủ tại Phụ lục A); kiểm chứng tính hợp lý kinh tế của mọi kết quả; và nội dung phân tích, thảo luận, khuyến nghị chính sách. Trợ lý AI không tự ý đặt ra giả định mà mọi điểm hiệu chỉnh đều được ghi nhận minh bạch.

**Các quyết định hiệu chỉnh do người làm chủ động đưa ra** (chi tiết tại Phụ lục A): nới hệ số công bằng λ từ 0,70 (vô nghiệm) về 0,68; mở rộng Bài 10 từ V1 (VSS = 0) sang V2 có nhu cầu tối thiểu; chọn các hệ số quy đổi động học và nền TFP; thêm trần hấp thụ lao động Bài 9; chuẩn hóa GDP trên cửa sổ phù hợp Bài 12; thiết kế lại phân phối xuất phát RL để khắc phục state aliasing Bài 11.

**Lưu ý quan trọng về dữ liệu.** Một số tham số định lượng trong bài (đặc biệt các hệ số động học, độ co giãn, và chỉ số vùng/ngành) là **giá trị hiệu chỉnh phục vụ minh họa phương pháp**, không phải số liệu thống kê chính thức. Trước khi sử dụng cho bất kỳ mục đích thực tế nào, cần đối chiếu và thay thế bằng dữ liệu chính thức từ Tổng cục Thống kê (nso.gov.vn) và các nguồn có thẩm quyền. Bài làm này có giá trị như một *trình diễn phương pháp luận và khung tư duy ra quyết định*, không phải một nghiên cứu định lượng đã được kiểm định để khuyến nghị chính sách trực tiếp.

---

## PHỤ LỤC C — Hướng dẫn chạy và danh mục sản phẩm

**Cấu trúc thư mục.**
```
aideom_vn/
├── data/           3 tệp CSV dữ liệu đầu vào
├── src/            10 module Python (mcdm, production, engine, rl_env, m1–m5, common)
├── scripts/        12 script bai01.py … bai12.py (mỗi script chạy một bài)
├── app/            app.py — giao diện Streamlit 4 tab
├── tests/          test_models.py — 14 unit test
├── outputs/        summary .txt mỗi bài + figures/ (28 hình PNG)
├── reports/        báo cáo này
├── requirements.txt
└── README.md
```

**Cài đặt và chạy.**
```bash
pip install -r requirements.txt          # numpy, pandas, scipy, pulp, cvxpy, pymoo, gymnasium, streamlit, plotly, pytest …
cd scripts && python3 bai01.py           # chạy từng bài (bai01 … bai12)
cd .. && python3 -m pytest tests/ -v     # 14 test, kỳ vọng PASS toàn bộ
streamlit run app/app.py                 # mở giao diện tương tác AIDEOM-VN
```

**Tổng quan sản phẩm.** 2.375 dòng Python · 14 unit test (PASS) · 28 hình · 12 tệp tóm tắt kết quả · 1 ứng dụng Streamlit 4 tab · báo cáo này.

**Danh mục 28 hình.**

| Bài | Hình |
|---|---|
| 1 | `bai01_tfp`, `bai01_fit`, `bai01_decomposition`, `bai01_forecast2030` |
| 2 | `bai02_allocation`, `bai02_sensitivity` |
| 3 | `bai03_ranking`, `bai03_heatmap` |
| 4 | `bai04_heatmap_equity`, `bai04_heatmap_noequity`, `bai04_lambda_curve` |
| 5 | `bai05_portfolio`, `bai05_bc_ratio` |
| 6 | `bai06_compare`, `bai06_sensitivity` |
| 7 | `bai07_pareto3d`, `bai07_parallel` |
| 8 | `bai08_trajectories`, `bai08_strategies` |
| 9 | `bai09_allocation`, `bai09_sankey` |
| 10 | `bai10_firststage`, `bai10_vss_evpi` |
| 11 | `bai11_learning_curve`, `bai11_policy` |
| 12 | `bai12_gdp_paths`, `bai12_radar`, `bai12_tradeoff` |

**Bảng số liệu chính trong báo cáo.** Bảng phân rã tăng trưởng (Bài 1) · Bảng giá bóng ràng buộc (Bài 2, 4) · Bảng kiến trúc 6 module (Bài 12) · Bảng KPI 5 kịch bản 2030 (Bài 12).

*— Hết báo cáo —*

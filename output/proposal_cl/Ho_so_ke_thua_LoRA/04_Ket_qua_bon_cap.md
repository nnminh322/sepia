# 04 · Kết quả kiểm định trên bốn cặp

## 1. Kiểm định chính theo review

Điểm % khi biết task và buộc chọn trong tập chuỗi nhãn chuẩn. Tập test O4 đã lọc, 192 câu mỗi task và 56 ở CB. Mỗi cột trung bình trên hai lượt rút đích × hai seed 7 và 27. Hai checkpoint nguồn thật dùng cùng một tập 128 câu cho mỗi task nguồn. Trực tiếp không huấn luyện trên đích, đã biết tập nhãn. Head dùng cùng nguồn thật đóng băng và học lớp đầu ra residual bằng đúng số mẫu đích. WiC xuất hiện sau CB, nên cột khác họ riêng CB là phép đối chiếu ngoại tuyến.

| Nguồn → đích | Độc lập | Cùng họ | Xáo nhãn nguồn | Khác họ | Trực tiếp | Head |
|---|---:|---:|---:|---:|---:|---:|
| Yelp → Amazon | 44,92 | 56,12 | 48,96 | 50,91 | 56,25 | **59,64** |
| MNLI → RTE | 81,12 | 80,34 | 76,95 | 78,26 | 82,55 | **83,33** |
| MNLI → CB | 93,75 | 93,30 | 91,52 | 94,64 | 82,14 | 92,86 |
| IMDb → Yelp | 43,88 | 40,62 | 42,32 | 49,09 | 40,36 | **60,29** |

Điều kiện đã đặt là hơn độc lập, xáo nhãn và head trên **cả Amazon lẫn RTE**. Không cặp nào trong bốn cặp thắng cả ba đối chứng cùng lúc. Dấu của chênh lệch được tính trước khi làm tròn. Đơn vị sau đây là điểm phần trăm.

- **Yelp → Amazon** thắng học độc lập +11,20 và thắng xáo nhãn +7,16 ở cả bốn tổ hợp. Nhưng so với gọi thẳng Yelp là −0,13, so với head là −3,52. Lợi ích lớn trước học độc lập chủ yếu đã có từ nguồn. Yelp ở đây học 128 mẫu nên không dùng con số 64,06 từ kho expert cũ làm mốc.
- **MNLI → RTE** thấp hơn độc lập 0,78 và thấp hơn head 2,99. Head dẫn trong cả bốn tổ hợp. MNLI dùng trực tiếp đạt 82,55 khi buộc chọn, còn greedy chỉ 61,20 do 28,91% câu sinh ra ngoài bộ nhãn đích.
- **MNLI → CB** cao hơn dùng trực tiếp 11,16 nhưng học độc lập cũng đạt 93,75. Cùng head trên T5 gốc đạt 93,75. Chưa cô lập được lợi ích thêm của MNLI ở ngân sách này.
- **IMDb → Yelp** thấp hơn head 19,66, khoảng bootstrap theo câu từ −24,35 đến −15,10, thua cả bốn tổ hợp. Đây là cặp từ hai nhãn sang năm mức. Phân biệt được cảm xúc chưa bảo đảm sinh đúng mức đánh giá.

Khoảng 95% theo câu cho cùng họ trừ head là [−7,68 đến +0,65] trên Amazon và [−6,12 đến +0,13] trên RTE. Hai khoảng đều chứa 0. Có cơ sở nói **warm start chưa chứng minh ưu thế**. Chưa đủ cơ sở tuyên bố head luôn tốt hơn trên tổng thể. Các khoảng có điều kiện trên đúng lượt train, không đo bất định khi thay nguồn, thay bộ nhãn hay đổi task. [Chênh lệch từng tổ hợp](Phu_luc/output/proposal_cl/transfer4/paired.csv) · [Tóm tắt ghép cặp](Phu_luc/output/proposal_cl/transfer4/deltas.csv).

## 2. Có lặp lại hiệu ứng SST-2 không?

Bảng sau dùng cùng 96 câu test ở mọi mốc, riêng CB dùng 56. Mỗi ô là chênh lệch forced giữa cùng họ và đối chứng. Cột cuối dùng đúng các câu như cột đầu. Điểm của cột cuối vì vậy có thể khác bảng 1. Dữ liệu 16 câu đã có đủ nhãn theo thiết kế.

| Cặp | 16 so độc lập | 16 so xáo | 16 so trực tiếp | 16 so head | 128 so độc lập |
|---|---:|---:|---:|---:|---:|
| Yelp → Amazon | +26,82 | +24,48 | −10,94 | −10,94 | +11,98 |
| MNLI → RTE | +20,31 | +35,94 | 0,00 | −1,04 | −2,60 |
| MNLI → CB | +10,71 | +36,16 | +4,91 | +1,34 | −0,45 |
| IMDb → Yelp | +9,38 | +5,73 | −1,82 | −16,41 | −5,73 |

**Hiệu ứng đầu quá trình có khái quát trong bốn cặp khi mốc so là học từ đầu.** Dấu dương vẫn còn khi buộc chọn. Ví dụ, ở 16 mẫu Amazon, học độc lập sinh ngoài bộ nhãn 79,17% trong khi cùng họ là 0%. Loại bỏ khả năng sinh ngoài bộ vẫn còn chênh 26,82 điểm. Nhưng chỉ CB vượt dùng trực tiếp ở mốc đó. Trong RTE và Amazon, một phần lớn ưu thế đã tồn tại ở bước 0. Đó là lý do cần tách khả năng dùng sẵn khỏi giá trị cập nhật.

**Cùng 8 bước vẫn có thể cho kết luận khác.** Trên RTE, 32 câu × 2 epoch cho lợi thế +0,78, còn 64 câu × 1 epoch cho +11,46. Nhánh độc lập thay đổi từ 81,51 xuống 70,31 trong khi cùng họ chỉ thay đổi từ 82,29 xuống 81,77. Số bước tiết kiệm không tự chuyển thành số nhãn tiết kiệm. Các phép so ngân sách chéo có trong [phân tích ít mẫu](Phu_luc/output/proposal_cl/transfer4/probe.md).

### Điểm tuyệt đối theo số mẫu

Mỗi hàng dưới đây dùng đúng hai epoch trên tiền tố N. Nguồn trực tiếp chỉ phụ thuộc checkpoint nguồn. Head học trên đúng N câu, không chạy theo lịch bước của LoRA. Các đường dùng cùng tập test rút gọn để tránh so nhầm mẫu số.

![Bốn đường học theo số mẫu và phương pháp](Hinh/duong_hoc.svg)

| Cặp | N | Độc lập | Cùng họ | Xáo | Khác họ | Trực tiếp | Head |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Yelp → Amazon | 16 | 19,01 | 45,83 | 21,35 | 20,05 | 56,77 | 56,77 |
| Yelp → Amazon | 32 | 16,15 | 48,96 | 37,50 | 34,64 | 56,77 | 54,17 |
| Yelp → Amazon | 64 | 24,22 | 47,66 | 32,29 | 32,81 | 56,77 | 57,03 |
| Yelp → Amazon | 128 | 46,35 | 58,33 | 52,08 | 53,39 | 56,77 | 61,20 |
| MNLI → RTE | 16 | 63,54 | 83,85 | 47,92 | 62,50 | 83,85 | 84,90 |
| MNLI → RTE | 32 | 81,51 | 82,29 | 51,04 | 74,48 | 83,85 | 84,11 |
| MNLI → RTE | 64 | 80,99 | 79,17 | 63,02 | 82,55 | 83,85 | 85,94 |
| MNLI → RTE | 128 | 83,59 | 80,99 | 78,12 | 79,17 | 83,85 | 86,20 |
| MNLI → CB | 16 | 76,34 | 87,05 | 50,89 | 87,05 | 82,14 | 85,71 |
| MNLI → CB | 32 | 81,25 | 87,50 | 70,98 | 83,04 | 82,14 | 87,95 |
| MNLI → CB | 64 | 91,96 | 93,75 | 86,61 | 93,30 | 82,14 | 90,18 |
| MNLI → CB | 128 | 93,75 | 93,30 | 91,52 | 94,64 | 82,14 | 92,86 |
| IMDb → Yelp | 16 | 23,18 | 32,55 | 26,82 | 24,22 | 34,38 | 48,96 |
| IMDb → Yelp | 32 | 25,78 | 30,99 | 29,95 | 32,29 | 34,38 | 50,78 |
| IMDb → Yelp | 64 | 32,29 | 40,62 | 31,25 | 41,41 | 34,38 | 57,29 |
| IMDb → Yelp | 128 | 45,05 | 39,32 | 45,05 | 48,18 | 34,38 | 61,72 |

### Cùng 8 bước và cùng 64 câu

Mỗi ô là điểm phần trăm của warm start cùng họ trừ LoRA độc lập. Hai cột đầu giữ số bước, hai cột cuối giữ số câu.

| Cặp | 32 × 2 | 64 × 1 | 64 × 2 |
|:--|--:|--:|--:|
| Yelp → Amazon | +32,81 | +19,79 | +23,44 |
| MNLI → RTE | +0,78 | +11,46 | −1,82 |
| MNLI → CB | +6,25 | +2,68 | +1,79 |
| IMDb → Yelp | +5,21 | +5,99 | +8,33 |

## 3. Định tuyến và câu trả lời

Ở 128 mẫu, Mahalanobis sai một lượt ở Amazon trên 384 quyết định của hai bộ train, không sai ở ba đích kia. Tổng cộng một lượt sai trên 1.264, có lặp câu test giữa hai bộ. Cùng quyết định route cho mọi nhánh. Với các dự đoán sai ID, đã dùng đầu ra thực của expert được gọi.

| Cặp | Đúng ID | Greedy độc lập | Greedy cùng họ | Cùng họ sau route | Head sau route |
|:--|--:|--:|--:|--:|--:|
| Yelp → Amazon | 99,74 | 45,05 | 56,12 | 56,12 | 59,64 |
| MNLI → RTE | 100,00 | 81,12 | 80,34 | 80,34 | 83,33 |
| MNLI → CB | 100,00 | 93,75 | 93,75 | 93,75 | 92,86 |
| IMDb → Yelp | 100,00 | 43,88 | 39,58 | 39,58 | 60,29 |

Ở ngân sách 128, cả bốn nhánh LoRA đều không có câu ngoài tập chuỗi chuẩn. Head chỉ làm phân loại hữu hạn. So sánh chính giữa head với LoRA dùng forced, không dùng EM sinh tự do. Không suy từ một lượt sai ID rằng forgetting cuối chuỗi đã được giải quyết.

## 4. Điều kiện của review

| Cặp | Đối chứng | Hiệu | Khoảng 95% theo câu | Thắng/hòa/thua |
|:--|--:|--:|--:|--:|
| Yelp → Amazon | Độc lập | +11,20 | +7,16 đến +15,23 | 4/0/0 |
| Yelp → Amazon | Xáo | +7,16 | +3,65 đến +10,68 | 4/0/0 |
| Yelp → Amazon | Head | −3,52 | −7,68 đến +0,65 | 1/0/3 |
| MNLI → RTE | Độc lập | −0,78 | −3,52 đến +2,08 | 1/0/3 |
| MNLI → RTE | Xáo | +3,39 | +0,26 đến +6,64 | 3/1/0 |
| MNLI → RTE | Head | −2,99 | −6,12 đến +0,13 | 0/0/4 |
| MNLI → CB | Độc lập | −0,45 | −2,68 đến +1,79 | 2/0/2 |
| MNLI → CB | Xáo | +1,79 | −1,79 đến +5,36 | 1/3/0 |
| MNLI → CB | Head | +0,45 | −1,79 đến +2,68 | 2/0/2 |
| IMDb → Yelp | Độc lập | −3,26 | −5,86 đến −0,78 | 2/0/2 |
| IMDb → Yelp | Xáo | −1,69 | −5,86 đến +2,47 | 3/0/1 |
| IMDb → Yelp | Head | −19,66 | −24,35 đến −15,10 | 0/0/4 |

Không cặp nào có cả ba hiệu trung bình dương. Kết quả đủ để dừng việc lấy warm start làm đóng góp chính theo tiêu chí đã đặt. Nó không chứng minh mọi cấu hình khởi tạo nguồn đều kém.

[Bảng đầy đủ theo ngân sách, NLL, AUC và từng tổ hợp](Phu_luc/output/proposal_cl/transfer4/tables.md) · [Dữ liệu từng lượt](Phu_luc/output/proposal_cl/transfer4/per_run.csv) · [Quyết định router](Phu_luc/output/proposal_cl/transfer4/routes.csv)

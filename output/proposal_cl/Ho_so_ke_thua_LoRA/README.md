# Kế thừa tri thức giữa các LoRA cô lập

**Hồ sơ nghiên cứu từ SigRoute đến kiểm định chuyển giao trên bốn cặp nhiệm vụ.** Bản đọc liền mạch nằm trong [Bao_cao.html](Bao_cao.html). Các chương Markdown bên dưới dùng được độc lập. Mở [mục lục phụ lục](Phu_luc/README.md) khi cần lần lại review, code, bảng theo seed hoặc dự đoán gốc.

## Kết luận để quyết định hướng bài

**Giữ cô lập tham số và bài toán kế thừa. Dừng việc lấy warm start cả A và B làm đóng góp chính.** Ở 16 mẫu đích, khởi tạo từ nguồn thật thắng nguồn xáo nhãn trong cả 16 tổ hợp của bốn cặp, hai lượt rút và hai seed. Ở 128 mẫu, chỉ Amazon có điểm trung bình cao hơn LoRA độc lập. Không cặp nào vượt đồng thời học độc lập, nguồn hoán vị và expert cũ đóng băng kèm head.

Phát hiện đáng theo tiếp là chênh lệch giữa **dùng được ngay**, **đọc được khi học đầu ra** và **cần thay đổi biểu diễn**. Khi dùng cùng một head, nguồn thật thắng cả backbone và nguồn xáo trên Amazon, RTE và Yelp ở cả bốn tổ hợp mỗi đích. CB là phản ví dụ. Những kết quả đó mới đo nguồn chỉ định trước và tập nhãn hữu hạn.

| Bốn cặp ở 128 mẫu | Học độc lập | Warm start | Nguồn thật + head | Warm start trừ head |
|---|---:|---:|---:|---:|
| Yelp → Amazon | 44,92 | 56,12 | 59,64 | −3,52 |
| MNLI → RTE | 81,12 | 80,34 | 83,33 | −2,99 |
| MNLI → CB | 93,75 | 93,30 | 92,86 | +0,45 |
| IMDb → Yelp | 43,88 | 40,62 | 60,29 | −19,66 |

Accuracy khi buộc chọn nhãn, đơn vị %. Hiệu tính theo điểm phần trăm trước làm tròn. Tập test O4 đã lọc gồm 192 câu mỗi đích và 56 câu ở CB. Không gộp các điểm này với AP của bản nộp hay EM ở các thí nghiệm cũ.

## Đọc theo câu hỏi

| Chương | Nội dung |
|---|---|
| [01 · Từ SigRoute đến câu hỏi nghiên cứu](01_SigRoute_va_routing.md) | Quyết định hội đồng, AP oracle, sáu lỗi Mahalanobis, prompt, H0, benchmark A–H và lý do dừng router động |
| [02 · Các thí nghiệm tiền đề](02_Tu_KD_den_LoRA.md) | KD A–G, liều KD, teacher, 105 cặp O4, bốn mức thích nghi, một LoRA duy nhất, hình học và pilot SST-2 |
| [03 · Thiết kế kiểm định](03_Giao_thuc.md) | Dữ liệu, thứ tự O4, đối chứng, số mẫu và số bước, cách chấm, những quyết định đã khóa |
| [04 · Kết quả chính](04_Ket_qua_bon_cap.md) | Cả sáu nhánh, mọi ngân sách, đầu ra hợp lệ, sau định tuyến, bất định và điều kiện đi tiếp |
| [05 · Tri thức còn đọc được không?](05_Kha_nang_doc_bieu_dien.md) | Backbone, nguồn hoán vị, đổi chéo hai đầu vào head, phép thử 64 + 64 và đối chiếu ít mẫu |
| [06 · Lý thuyết và tính mới](06_Ly_thuyet_va_prior_work.md) | Biểu diễn, khả năng đọc, tối ưu LoRA, prior work, giả thuyết cạnh tranh và giới hạn suy luận |
| [07 · Hướng phát triển](07_Huong_phat_trien.md) | Kiến trúc, thí nghiệm kế tiếp, quyết định cấp tham số và những phát biểu có thể giữ khi viết lại bài |
| [08 · Kiểm tra và tái lập](08_Du_lieu_va_tai_lap.md) | Đường dẫn, mã nguồn, từ điển dữ liệu, phạm vi lưu trữ, hướng dẫn tính lại và kiểm tra checksum |

Nếu đang quyết định viết bài, đọc 04, 05 và 07 trước. Nếu đang rà soát phản biện, bắt đầu từ 01 và 02. Các nhận định cũ được giữ trong phụ lục theo thời điểm viết. Khi nhận định thay đổi sau một đối chứng mới, ưu tiên kết quả đúng giao thức và quyết định trong các chương trên.

## Phạm vi

Hồ sơ là bản tổng hợp kết quả đã chạy. Chương 07 mô tả công việc chưa thực hiện. Các kết quả 64 + 64 và đổi chéo đầu vào head là thăm dò sau khi xem bảng chính. Bộ hồ sơ mang theo dự đoán để tính lại bảng bốn cặp. Trọng số lớn, dữ liệu huấn luyện thô và môi trường MLX vẫn nằm trong dự án gốc.

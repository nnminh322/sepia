# 02 · Từ distillation đến tái sử dụng LoRA

## 1. Có cần đúng teacher cho từng câu?

Knowledge distillation (KD) cho student học thêm từ phân bố đầu ra của teacher. Ba đợt thí nghiệm lần lượt kiểm tra cách chọn teacher, cách chọn mẫu và phần đóng góp của teacher đã học nhãn nguồn.

**A–G.** Trên Amazon, RTE và MultiRC, mỗi task có 128 mẫu học và 192 câu chấm. Metric là EM khi cấp đúng task. Một lượt thăm dò chưa đủ để xếp hạng thuật toán.

| Nhánh | Amazon | RTE | MultiRC | Trung bình | Số đúng trên 576 |
|---|---:|---:|---:|---:|---:|
| A · CE | 41,15 | 79,69 | 72,40 | 64,41 | 371 |
| B · Geometry | 40,10 | 80,21 | 70,83 | 63,72 | 367 |
| C · B + KD backbone đã cân hệ số | 42,19 | 81,77 | 71,35 | 65,10 | 375 |
| D · B + nguồn cũ ngẫu nhiên | 45,31 | 80,73 | 71,35 | 65,80 | 379 |
| E · B + nguồn cũ cố định | 41,15 | 80,73 | 70,31 | 64,06 | 369 |
| F · B + KD SigRoute | 48,96 | 80,73 | 72,92 | 67,53 | 389 |
| G · B + xáo teacher của F | 49,48 | 81,77 | 71,88 | 67,71 | 390 |

F thêm ròng 22 câu so với B. G thêm 23. Kết quả chưa cho thấy chọn đúng teacher cho từng câu bằng SigRoute là điều kiện tạo ra lợi ích. [Thiết kế và kết quả A–G](Phu_luc/output/ag128/README.md)

**Tỷ lệ câu nhận KD.** Giữ Yelp làm teacher, thay tỷ lệ mẫu Amazon nhận KD, kiểm soát tổng trọng số ở các nhánh có KD. Có 40 student, năm seed trên cùng bộ học và hai tập chấm rời nhau. 0% và 100% là hai mốc dùng chung.

| Tỷ lệ | Random trên tập cũ | SigRoute trên tập cũ | Random trên tập mới | SigRoute trên tập mới |
|---|---:|---:|---:|---:|
| 0% | 44,79 | 44,79 | 46,25 | 46,25 |
| 25% | 47,08 | 47,60 | 48,13 | 47,08 |
| 50% | 46,56 | 46,04 | 49,90 | 47,08 |
| 75% | 46,15 | 46,35 | 45,94 | 48,96 |
| 100% | 45,83 | 45,83 | 48,13 | 48,13 |

Không thấy ưu thế ổn định của SigRoute. Chọn ngẫu nhiên 50% là đối chứng đơn giản cho vòng kế tiếp. Mức này chưa được chứng minh tối ưu. [Kết quả và độ lệch giữa seed](Phu_luc/output/yelp_amazon/README.md)

**Teacher thật so với backbone.** Dùng năm bộ Amazon rời nhau × ba seed, cùng 64/128 câu nhận KD, 384 câu chấm mới. Không KD đạt 41,94%, backbone 39,95%, Yelp 43,28%. Lợi thế 3,33 điểm của Yelp so với backbone bao gồm cả việc backbone thấp hơn không KD 1,99 điểm. So không KD, Yelp thêm 1,34 điểm, khoảng bootstrap theo bộ, seed và câu từ −4,03 đến +6,22. Xáo logits giữa những câu **cùng nhãn** vẫn đạt 43,63%. Kết quả tương thích với tín hiệu cấp lớp, regularization hoặc cả hai. [Đối chứng teacher](Phu_luc/output/amazon_teacher/README.md)

| Phép xáo | Yếu tố bị phá | Yếu tố giữ lại |
|---|---|---|
| A–G | Liên kết ví dụ với danh tính teacher trong F | Các teacher đã huấn luyện |
| KD trên Amazon | Liên kết câu với logits trong cùng lớp | Tín hiệu cấp nhãn và teacher thật |
| Kiểm định bốn cặp | Liên kết input với nhãn khi huấn luyện nguồn | Input, tần suất nhãn, khởi tạo và thứ tự batch |

Không dùng kết quả của một phép xáo để trả lời câu hỏi của phép khác. Không có bằng chứng để quy toàn bộ 1,18 AP trong bài cũ cho riêng regularization hoặc chuyển giao.

## 2. Tận dụng trực tiếp nguồn cũ mạnh đến đâu?

| Thí nghiệm | Kết quả | Bài học |
|---|---|---|
| [105 cặp hợp lệ theo thứ tự O4](Phu_luc/output/o4_direct/README.md) | Chỉ Yelp → Amazon vượt LoRA học 128 mẫu khi sinh tự do, 64,06 so với 45,14 | Gọi expert trực tiếp không tổng quát trên chuỗi |
| [Bốn mức thích nghi](Phu_luc/output/o4_readout/README.md) | 14 đích sau MNLI. Sinh tự do 20,53, buộc chọn 60,13, residual head 71,90, LoRA mới 70,82 | Biết tập nhãn và học bộ đọc có giá trị lớn. Nguồn cũ chưa cân bằng ngân sách |
| [Một LoRA MNLI](Phu_luc/output/o4_sequential/README.md) | Residual head 64,54, linear 66,47, LoRA riêng 70,82 | Một biểu diễn duy nhất chưa đủ. DBpedia và Yahoo đóng góp lớn vào thiếu hụt của linear |
| [Đổi vị trí đọc backbone](Phu_luc/output/cl_axis/README.md) | Chọn encoder hoặc decoder gốc đạt 71,00. Thêm decoder MNLI đạt 71,44 | Phải so với backbone có cách đọc phù hợp |
| [Pool LoRA nguồn 128 mẫu](Phu_luc/output/acquisition/README.md) | Chọn giữa backbone và nguồn đạt 73,23 so với 71,00. Bỏ bốn task sentiment, hiệu còn +0,91, khoảng từ −0,88 tới +2,58 | Nguồn được chọn với trợ giúp của checkpoint ngân sách lớn, chưa phải truy hồi online sạch |

Ở phép bốn mức, nguồn được chọn trong prefix O4 bằng 32 câu train đích. Ba mức đầu giữ cùng nguồn. Trên 11 đích mà expert buộc chọn còn kém LoRA mới, head thu hẹp 93,06% chênh lệch trung bình. Nếu giới hạn mỗi task chỉ được ghi nhận tới khi bắt kịp LoRA, tỷ lệ còn 78,00%. Không suy ra mọi task đều chỉ cần head.

### Vì sao cùng tên Yelp → Amazon lại có nhiều con số?

| Con số | Nguồn và tập chấm | Cách hiểu |
|---|---|---|
| 57,55 | Expert Yelp trong nghiên cứu teacher, tập chấm mới 384 câu | EM của teacher. Student KD là 43,28 |
| 64,06 | Expert lịch sử trong khảo sát O4, 192 câu | EM sinh tự do. Expert cũ có thể học nhiều hơn 128 câu |
| 56,25 | Nguồn 128 câu, hai seed trong kiểm định bốn cặp | Forced ở bước 0. Greedy chuẩn là 55,99 |
| 59,64 | Chính nguồn 128 câu, thêm head học 128 nhãn đích | Forced sau thích nghi đầu ra |

Đơn vị đều là %, nhưng thay đổi ngân sách, checkpoint, tập chấm hoặc quy tắc dự đoán. Chỉ tính chênh lệch trong cùng giao thức.

## 3. Pilot Yelp → SST-2 và vấn đề khởi tạo

[Pilot ba seed](Phu_luc/output/proposal_cl/lora_mechanism/README.md) kiểm tra sao chép LoRA và các nhóm module.

| Khởi tạo | EM bước 8 | Forced bước 8 | Ngoài bộ nhãn bước 8 | EM bước 32 |
|---|---:|---:|---:|---:|
| Độc lập | 24,31 | 71,53 | 71,18 | 91,15 |
| MNLI toàn bộ | 21,88 | 85,24 | 76,56 | 88,89 |
| Yelp toàn bộ | 94,10 | 93,92 | 0,00 | 91,32 |
| Chỉ encoder Yelp | 90,28 | 90,45 | 0,00 | 89,93 |
| Chỉ cross-attention Yelp | 84,72 | 85,07 | 0,35 | 92,01 |
| Chỉ decoder self-attention Yelp | 82,99 | 82,81 | 0,00 | 92,01 |

Ở bước 8, Yelp hơn học độc lập 69,79 điểm EM. Khi buộc chọn chỉ còn +22,40 theo số chưa làm tròn, so với MNLI là +8,68. Bước 32 còn +0,17, khoảng theo câu từ −2,26 đến +2,60. AUC của điểm Good trừ Bad ở token đầu đã đạt 96,60 trước khi học SST-2, trong khi greedy chưa sinh Good/Bad ở token đầu. Xếp hạng, chọn đúng nhãn và sinh một chuỗi hợp lệ là ba tiêu chí khác nhau.

**Vì sao tạm bỏ cách mượn riêng A?** Trên 45 checkpoint O4, độ chồng không gian hàng A của hai task khác nhau cùng seed đạt 97,14%, còn cùng task khác seed chỉ 1,01%. Chuyển riêng A của Yelp đạt EM cuối 89,41 so với 90,80 của ngẫu nhiên cùng phổ và 90,80 của MNLI. Không đủ bằng chứng đồng nhất không gian A với năng lực ngữ nghĩa.

**Vì sao chưa định vị được “tầng lưu cảm xúc”?** Đạo hàm cục bộ của thay đổi logit gợi ý phép chiếu Q ở encoder. Khi bỏ Q tầng 1–8 của Yelp, AUC vẫn đạt 96,26 so với 96,60 khi bật toàn bộ. Chỉ bật nhóm đó đạt 77,06. Vị trí nhạy với nhiễu nhỏ chưa chắc là thành phần bắt buộc của hành vi toàn mạng.

**Quyết định sau pilot.** Chuyển từ câu hỏi về tốc độ đạt EM trên một đích sang kiểm định ngân sách mẫu trên bốn cặp. Đưa nguồn xáo nhãn, nguồn khác họ, nguồn dùng trực tiếp và expert cũ kèm head vào cùng phép thử. Phân rã loss chỉ phục vụ chẩn đoán.

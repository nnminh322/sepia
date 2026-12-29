# 01 · Từ SigRoute đến câu hỏi nghiên cứu

## Hai điều kiện của continual learning với các nhánh cô lập

Khi backbone, LoRA, head và cách tiền xử lý của một nhiệm vụ cũ đều cố định, cùng đầu vào sẽ cho cùng kết quả nếu chọn lại đúng đường tính toán và giải mã tất định. Khi số task tăng, router có thêm ứng viên. Một câu từng đúng có thể bị chuyển sang expert khác. Ngược lại, một expert khác đôi khi cũng cho đáp án đúng. Vì thế phải đo đồng thời độ chính xác task ID, chất lượng câu trả lời và mức thay đổi trên task cũ.

Điều kiện thứ hai là lịch sử giúp học task mới. Với cùng dữ liệu đích, tài nguyên và cách chấm, hệ thống có thể học tốt hơn, dùng ít nhãn hơn hoặc tránh cấp thêm tham số nhờ kinh nghiệm đã lưu. Nếu một hệ thống chỉ thêm một LoRA độc lập cho mỗi task, nó vẫn giải quyết một phần vấn đề giữ năng lực cũ. Lợi ích chuyển giao và khả năng mở rộng còn phải kiểm chứng riêng.

## Review đã buộc thay đổi lập luận như thế nào?

[Hồ sơ OpenReview](Phu_luc/submission/sigroute_openreview_reviews.md) ghi nhận quyết định từ chối bài 17901 tại AAAI-27. Các reviewer nêu bốn vấn đề. Bản [đối chiếu theo từng reviewer](Phu_luc/output/sigroute/doc-va-doi-chieu.md) giữ chi tiết rebuttal và bằng chứng.

| Vấn đề | Bằng chứng cần có | Cách xử lý sau nghiên cứu |
|---|---|---|
| Vì sao cần một mô hình phân phối phức tạp? | So cùng expert với một tâm, covariance chung và prompt lookup | Đặt Mahalanobis làm nền, chỉ giữ cơ chế phức tạp khi có lợi ích đo được |
| Nếu task chồng lấn, router dựa vào gì? | Cùng nội dung với yêu cầu khác, cùng yêu cầu với cách viết khác | Tách ID dataset, họ expert hợp lệ và đáp án cuối |
| Huấn luyện mới giúp ở đâu? | Oracle task ID, tự route, đối chứng xáo, backbone và head | Xem xét giá trị của lịch sử ở đầu ra và trong quá trình học |
| Khi tăng task, ngân sách có công bằng? | Số tham số, số lần forward, chi phí chọn nguồn, đường học và seed | Không nhận khả năng mở rộng từ kết quả O4 ngắn |

[ACL_review.md](Phu_luc/output/proposal_cl/ACL_review.md) là phản biện mô phỏng cho đề xuất kế thừa về sau. Nó không phải quyết định chính thức của ACL. Các đánh giá bổ sung trong thư mục Claude được giữ như phản biện độc lập, không nhập vào trung bình các lượt chạy của dự án.

## Đọc lại AP của O4

| Router | Expert Base | Expert Full | Full trừ Base |
|---|---:|---:|---:|
| Prototype L2 | 76,42 | 80,70 | +4,28 |
| SigRoute | 80,23 | 81,47 | +1,24 |
| Cấp đúng task | 80,38 | 81,56 | +1,18 |

Đổi L2 sang SigRoute giúp +3,81 điểm với expert Base, còn +0,77 với expert Full. Không được cộng hai hiệu ứng đo ở các điều kiện khác nhau. Khi giữ SigRoute và thay Base bằng Full, khoảng cách tới oracle thu hẹp từ 0,15 xuống 0,09. Từ các số đã làm tròn, 1,24 điểm tăng gồm 1,18 điểm còn hiện diện khi biết task và 0,06 điểm thu hẹp khoảng cách với oracle. Đây là phép phân tích số học. Để quy 1,18 cho KD hay chuyển giao, cần cô lập từng thành phần huấn luyện. Các thí nghiệm 128 mẫu sau đó không trực tiếp tái lập chênh AP toàn chuỗi này.

## Sáu lỗi Mahalanobis thực sự giới hạn điều gì?

[Kiểm toán Long Sequence](Phu_luc/output/gap_audit/README.md) phân biệt ba mẫu số.

| Phép đo | Kết quả | Phạm vi |
|---|---|---|
| Dự đoán ngoài fold trên train | Một tâm với covariance chung sai 6/55.650. OAS với 128 mẫu sai 12/55.650 | Không được ghi như lỗi trên test chính thức |
| Giải mã thật, prompt gốc | Mahalanobis một tâm sai 0/720 ID và đạt 605/720 EM, bằng cấp đúng ID | 48 câu mỗi task, cùng checkpoint |
| Tra mẫu câu của dữ liệu gốc | Đúng 70.861/70.861 ở Long Sequence, 1.197/1.197 ở SuperNI | [Tra chuỗi trước tokenization](Phu_luc/output/prompt_audit/README.md), COPA nhận phần còn lại, không đo AP mới |

Đây là bằng chứng benchmark có tín hiệu rất dễ khai thác. Nó chưa xác nhận mạng chỉ đọc instruction. Trong [can thiệp prompt](Phu_luc/output/acl_revision/README.md), cắt instruction chỉ khi chấm làm số lỗi Mahalanobis tăng từ 0 lên 119/720. Khi bỏ ở cả lúc fit và chấm, lỗi còn 17/720. Khác biệt giữa hai điều kiện còn bao gồm dịch chuyển phân phối đầu vào. Phần thân câu có thể chứa cấu trúc, chủ đề, tên trường, độ dài và cả yêu cầu.

Trong 384 lượt cho cùng 192 nội dung với hai yêu cầu trả lời khác nhau, router T5 một tâm chỉ chọn đúng họ đáp án 205/384, đúng EM 151/384 và chỉ 10/192 nội dung được trả lời đúng ở cả hai yêu cầu. Đây là can thiệp chẩn đoán có chủ đích. Không dùng tỷ lệ này thay cho kết quả trên benchmark tự nhiên.

## Vì sao chưa thể chọn attention hay hình học làm đóng góp?

Nếu trong train mỗi yêu cầu chỉ đi cùng một miền, quy tắc theo yêu cầu và quy tắc theo miền có thể khớp hoàn toàn dữ liệu quan sát. Khi chúng bất đồng, chỉ có task ID không xác định duy nhất quy tắc cần học. Đây là vấn đề nhận dạng được giả thuyết, còn gọi là H0 trong các ghi chú. Nó cũng có thể xuất hiện khi học chung. Yếu tố riêng của CL là liệu tín hiệu học được ở các task trước còn chuyển được khi đã mất dữ liệu cũ.

Tách ba câu hỏi. Thông tin có còn trong biểu diễn không? Scorer có dùng đúng thông tin không? Khi chấm sai, expert được chọn có thực sự trả lời kém hơn không? Cùng một vector gộp vẫn có thể chứa cả dấu hiệu miền lẫn yêu cầu. Attention có cùng quy tắc chấm cho từng hàng cũng bất biến khi chỉ hoán vị các hàng và mask tương ứng. Vì thế một ví dụ chỉ thay thứ tự hàng không chứng minh attention mạnh hơn mean. Mahalanobis có thể khuếch đại dấu hiệu miền nếu nó ổn định trong từng task.

Phản biện [turn 2](Phu_luc/output/proposal_cl/claude%20review/turn2/Danh_gia_phan_bien_identifiability.md) cho thấy gộp attention có dữ liệu đối chứng đạt 95,8% so với mean 38,0% trên câu ghép của task mới. Nhưng 32 token đầu có thể giải hết khi chỉ dẫn luôn đứng đầu. Kết quả này còn nhạy với cách viết lại. Cần giữ nó như bằng chứng về sự phụ thuộc giao thức. Xem [kiểm tra biểu diễn](Phu_luc/output/representation_review/README.md) và [năm phép thử](Phu_luc/output/request_routing/results.md).

## Thử lại trên benchmark tự nhiên

Điểm cuối chuỗi sau khi chọn nhóm và áp dụng head thống kê, trung bình năm chuỗi. Mỗi E/F/G trung bình thêm ba seed trong mỗi chuỗi. Nguồn là [A–H và đối chứng J](Phu_luc/output/routing_ah/README.md). Bộ mã hóa T5-Large đóng băng, không có LoRA sinh văn bản trong phép thử này.

| Phương pháp | BANKING77 | CLINC150 | FewRel |
|---|---:|---:|---:|
| B · Mean và Mahalanobis | 90,67 | 95,23 | 67,09 |
| E · Attention học ở task 1 rồi khóa | 88,27 | 90,89 | 74,57 |
| F · Cập nhật attention tuần tự | 79,53 | 85,38 | 71,09 |
| G · Học lại attention trên train đã mở | 88,13 | 90,87 | 74,22 |
| J · Logistic học chung trên mean | 92,46 | 96,39 | 71,18 |
| H · Biết task ID | 98,18 | 99,52 | 93,70 |

Oracle được thu hẹp tập ứng viên. Chênh lệch với oracle không phải phần có thể lấy lại bằng một router tốt hơn. J cũng chỉ là đối chứng tuyến tính trên mean. Hai bộ intent ủng hộ cách đọc cố định. Với FewRel, nối hai span theo vai trò cải thiện 14,53 điểm so với B. Trong phép chọn view có điều kiện, lợi ích của việc biết thêm đối thủ so với luôn dùng hai span chỉ 0,013 điểm. Các phép đo này dùng mẫu số khác nhau.

**Quyết định.** Giữ Mahalanobis như đối chứng ở O4. Muốn mở lại nhánh routing, cần dữ liệu chuẩn mà quy tắc đơn giản thất bại, lỗi route thực sự làm giảm chất lượng đầu ra và phương pháp mới cải thiện trên câu tự nhiên chưa nhìn thấy. Đưa các nghiên cứu về biểu diễn đối thủ, attention động và bản chất ngôn ngữ học sang phụ lục.

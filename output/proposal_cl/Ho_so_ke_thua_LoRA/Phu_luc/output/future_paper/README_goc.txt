# Hồ sơ nghiên cứu riêng cho paper tiếp theo

Đã chụp lại 14 thư mục kết quả trước khi bắt đầu đợt sửa SigRoute cho ACL, ngày 25/12/2026. [Danh sách kiểm tra](manifest.csv) gồm 1.597 tệp với 2.006.128.672 byte. Từng tệp đã được đối chiếu SHA-256 với bản gốc trong sepia/output. Các bản gốc được giữ nguyên để các script và đường dẫn của thí nghiệm cũ tiếp tục hoạt động. Thư mục này và thư mục acl_revision độc lập. Các bản sao không tự đồng bộ với thay đổi tiếp theo.

## Đọc theo câu hỏi

| Câu hỏi | Tài liệu và kết quả |
|---|---|
| Vì sao xuất phát từ bài toán routing? | [Bản nộp và review](output/sigroute/doc-va-doi-chieu.md) · [Kế hoạch cũ](output/resubmit/README.md) · [Kiểm tra chứng cứ](output/resubmit/evidence.md) |
| Task ID có thể được mã hóa bằng prompt không? | [Kiểm tra mẫu câu](output/prompt_audit/README.md) · [Đối chứng Mahalanobis, giải mã và thay prompt](output/gap_audit/README.md) |
| Học task mới có thể gây hại cho ai? | [Hướng A](output/direction_a/method.md) · [Task mới và tri thức mới](output/knowledge_novelty/method.md) · [Tín hiệu chuyển giao](output/transfer_signal/README.md) |
| KD có lợi ích riêng từ lịch sử không? | [Thiết kế](output/forward_kd/README.md) · [Các đối chứng A–G](output/ag128/README.md) · [Tỷ lệ KD](output/yelp_amazon/README.md) · [Yelp so với backbone](output/amazon_teacher/README.md) |
| Khi nào cần LoRA mới? | [105 cặp chuyển giao](output/o4_direct/README.md) · [Bốn mức thích nghi](output/o4_readout/README.md) · [Một LoRA cho cả chuỗi](output/o4_sequential/README.md) |
| Xem biểu đồ và bảng chi tiết | [Expert trực tiếp](output/o4_direct/compare.html) · [Mức thích nghi](output/o4_readout/compare.html) · [Chuỗi O4](output/o4_sequential/compare.html) · [Checkpoint chính](output/o4_sequential/models/) |

## Hướng phát triển đã tách khỏi bản ACL

Câu hỏi trung tâm là có thể nhận ra lúc cần đổi biểu diễn từ dữ liệu hiện tại trước khi tiêu tốn chi phí học LoRA hay không. Ba lựa chọn quan trọng là đọc từ backbone, đọc từ expert cũ và học LoRA riêng. Cần tính thêm chi phí thăm dò và rủi ro chọn nhầm khi không có task ID.

- Tránh kết luận teacher đúng nhờ khoảng cách input. Các đối chứng hoán vị teacher, backbone cùng mask và no-KD đều cần giữ. Bằng chứng có ích trên một số cặp như Yelp và Amazon chưa chứng minh cơ chế chọn teacher nói chung.
- Ở thí nghiệm đầu ra trên O4, việc dùng lại toàn bộ prefix cũ có lợi thế về ngân sách nguồn. Đối chứng một LoRA MNLI chỉ có 128 mẫu vẫn hoạt động tốt ở một số task. DBpedia và Yahoo cho thấy phần thiếu hụt khi giữ cố định biểu diễn. Không dùng các task đã xem để vừa đặt vừa chứng minh quy tắc mở expert.
- Bước tiếp theo là kiểm tra ngân sách ngang nhau, dùng các LoRA 128 mẫu có sẵn ở từng prefix. Chọn cách thích nghi từ dự đoán ngoài fold chỉ trên task hiện tại. Kiểm tra thành công trên thứ tự và dữ liệu khác, đo EM, số LoRA, số lượt thử, tham số, thời gian và forgetting. Tách tác dụng của việc biết task ID khỏi chuyển giao.

## Phạm vi lưu

Đã lưu toàn bộ mã, Markdown, HTML, kết quả theo mẫu và checkpoint nằm trong 14 thư mục. Các liên kết src, data, submission ở cấp này trỏ về kho gốc. Dữ liệu thô, môi trường Python, cache T5-Large ở ~/Library/Caches/sepia-ag128 và các log hoặc checkpoint lịch sử ở ~/Desktop/sepia vẫn là phụ thuộc bên ngoài. Đây không phải gói tái lập độc lập trên máy khác. Nếu chạy lại từ snapshot, đọc phần reproduce của từng nghiên cứu và dùng một bản sao làm việc để giữ nguyên manifest. Các tài liệu kế hoạch cũ được lưu theo thời điểm viết. Khi có kết quả kiểm định sau đó, ưu tiên các báo cáo thí nghiệm trực tiếp.

Kiểm tra checksum tại đây bằng lệnh `python3 verify_snapshot.py`.

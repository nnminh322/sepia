# Khi nào nên kế thừa LoRA trong học liên tục?

Bắt đầu với [bản PDF](Proposal_LoRA.pdf), [bản Word](Proposal_LoRA.docx) hoặc [Markdown](Proposal_LoRA.md). Đây là đề xuất nghiên cứu. Trạng thái "planned" trong ma trận thí nghiệm có nghĩa là chưa chạy.

## Cấu trúc hồ sơ

- [Cấu hình đề nghị](protocol/config.json) mô tả ngân sách, thứ tự, seed và các ngưỡng. Chưa đăng ký trước. Chốt hash sau khi kiểm tra dữ liệu và trước khi truy cập tập xác nhận.
- [Ma trận giai đoạn A](protocol/pilot_matrix.csv) có 360 cấu hình. Ba cấu hình đầu của từng tổ hợp chỉ khớp bộ đọc. Các mốc học ngắn của chính sách trên T phải chạy riêng, vì đường học đủ dùng cả T và V.
- [Hàm chọn phương án](protocol/selector.py) nhận NLL trên các câu hiện tại. [Hướng dẫn](protocol/README.md) giải thích cách gọi, điều kiện sử dụng và nhật ký cần lưu.
- [Bảng đối chứng 128 nhãn](evidence/robust.csv) và [chênh lệch ghép cặp](evidence/robust_pairs.csv) dùng 128 câu train nguồn giống nhau. Xem [gói kiểm tra](evidence/check_128.zip) để truy xuất mã và các điều kiện. Không cần giải nén gói này để đọc đề xuất.
- [Kết quả transfer4](evidence/results.csv) là các lượt O4 trước đây. Phần warm start trong đó cập nhật bản sao nguồn. Không dùng cột này làm kết quả của nhánh phần dư.
- Các tệp turn7 và turn8 được lấy từ tài liệu phản biện trong repo. Các tệp reconstruction, disjoint, pc_semantics, edit_stats, inc_contrasts, similarity và hình PCA là bằng chứng bổ sung về biểu diễn đóng băng.

Bộ tài liệu không chứa trọng số, dữ liệu huấn luyện hay đoạn văn gốc. Tái lập các thí nghiệm lịch sử cần repo và cache nội bộ. Tài liệu không bao gồm trình huấn luyện cho kiến trúc residual mới.

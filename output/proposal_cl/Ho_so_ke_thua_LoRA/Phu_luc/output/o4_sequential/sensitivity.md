# Đối chứng bổ sung về nguồn MNLI

Bổ sung sau khi bắt đầu chạy chuỗi chính, trước khi có kết quả đủ một seed. Lượt này chỉ dùng cho phân tích sau huấn luyện. Dùng duy nhất checkpoint MNLI seed 7 từ chính kho lịch sử của phép so sánh bốn mức. Giữ nguyên 128 nhãn học head cùng seed chia fold 7, 27 và 47. Chỉ tính 14 task sau. Kiểm tra dự đoán trước head theo từng dòng với kết quả MNLI cũ. Trên các task mà kho đã chọn MNLI, dự đoán sau head cũng phải trùng.

Hai hiệu trung bình nối tiếp giúp biết điểm chênh xuất hiện ở đâu trong phép đo. (1) Từ MNLI 128 mẫu sang checkpoint MNLI lịch sử. Số mẫu, cách huấn luyện và số seed nguồn khác nhau. (2) Từ một MNLI lịch sử sang chọn trong toàn bộ prefix lịch sử. Cùng checkpoint MNLI, cùng quy tắc fit head. Phần này đo giá trị thêm của các nguồn khác dưới cách chọn bằng 32 mẫu. Chưa đo một kho mà mỗi expert chỉ được học 128 mẫu. Không dùng kết quả để thay nguồn, head hoặc quy tắc chính.

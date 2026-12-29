# Thăm dò quyết định dùng lại một nguồn

Đã biết điểm từng task của thí nghiệm O4 MNLI. Chốt cách đối chiếu này trước khi tính điểm chọn và hình học mới. Phân tích hậu nghiệm trên cùng dữ liệu, không xác nhận độc lập.

Một nguồn MNLI 128 với ba seed 7, 27, 47. Với mỗi task trong 14 task sau, so với backbone ở đúng phương thức học một head tuyến tính độc lập trên 128 mẫu. Đầu vào probe là trạng thái đầu decoder T5-Large. Dùng lại điểm đánh giá đã lưu, không chọn theo test. Tách biệt với câu hỏi về routing. Nguồn mới không được thêm vào bank ở thí nghiệm này.

1. Đối chứng luôn backbone, luôn MNLI, chọn ngẫu nhiên đều (kỳ vọng), chặn trên nhìn test chỉ để tham khảo.
2. Chọn nguồn có NLL nhỏ hơn theo 3-fold trên 128 mẫu. Dùng đúng split và grid có sẵn cho từng nhánh. Khi hòa chọn backbone. So với lựa chọn theo điểm dự đoán trực tiếp trên train, không học head, tính log xác suất nhãn có cả EOS. Đo thêm ở cùng mức phạt cố định 0,01 và khi quy tắc gốc được áp dụng cho head hiệu chỉnh. Không tối ưu theo các đối chứng phụ.
3. Đo từ đặc trưng trên train. So đổi trung bình, thay đổi hình học tương đối, và thay đổi tương quan giữa kernel đặc trưng và kernel nhãn one-hot sau khi trừ tâm (linear CKA). Đo cả bản U-centered không đường chéo cho bias chiều cao. Hai bản sau dùng nhãn. Thêm đối chứng không nhãn là tỷ lệ độ dời tâm trên độ phân tán backbone. Định lượng Spearman giữa các tín hiệu và lợi thế EM đã học head trung bình theo task. Hình học mô tả, không chứng minh nguyên nhân. Giữ toàn bộ 14 task và điểm từng task.
4. Báo EM macro, bao nhiêu quyết định cùng chiều trên các task, khoảng ghép cặp resample seed và test trong task. Chỉ diễn giải có điều kiện. Không đếm 42 lần như 42 task độc lập. Câu hỏi nghiên cứu là nên ưu tiên cơ chế nào, không tuyên bố method.

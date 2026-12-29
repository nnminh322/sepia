# Thử lại trên WNUT sau khi xem điểm MAMS

Dùng WNUT-17 để kiểm tra xem kết quả ở khía cạnh sentiment có lặp ở miền khác. Mỗi văn bản có một loại thực thể hiện diện và một loại vắng mặt được chọn ngẫu nhiên theo nhãn BIO. Hỏi có/không về từng loại. Tạo hai câu cùng túi token. Dùng khung train và test khác MAMS, bao gồm trường hợp hỏi sau khi loại khía cạnh đầu và trường hợp ngược lại. Đây là mô phỏng routing tới detector riêng từng loại, không phải chấm điểm NER gốc. Lấy tối đa 600 thân train và 300 test. Cố định thứ tự và kết quả theo thân, không cộng gộp hai bộ.

Đối chứng bổ sung cho cả hai bộ sau khi có kết quả MAMS. Để tránh lẫn lộn hiệu ứng huấn luyện câu hai tên với test một tên, thêm một điều kiện train chỉ nêu một mục tiêu cho mỗi truy vấn, chấm cách hỏi đơn mới và cách hỏi hai tên. Dùng lại chính tập ví dụ. Dùng cùng số lượt train, không trộn thêm hai dạng. Không dùng test để chỉnh hyperparameter. Tên thay thế chỉ là chẩn đoán, một số cặp không hoàn toàn đồng nghĩa.

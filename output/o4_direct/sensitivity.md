# Kiểm tra độ nhạy bổ sung

Bổ sung sau khi đã thấy kết quả đến SST-2. Không thay đổi lựa chọn, điểm hay định nghĩa của phép thử chính.

- Với mỗi task từ CB đến Yahoo, giữ nguyên danh tính nguồn đã chọn bằng 32 câu của lượt seed 7. Thay riêng hai ma trận A, B bằng adapter cùng task, cùng vị trí O4 nhưng được học ở seed 43. Giữ nguyên câu chấm và student. Không dò lại 105 cặp ở seed 43. Kết quả kiểm tra độ nhạy với checkpoint của nguồn đã chọn.
- Giữ nguyên tập chấm Amazon của O4. Chấm lại toàn bộ 15 student không KD đã học riêng ở D1–D5 với 3 seed trong [thí nghiệm trước](../amazon_teacher/README.md). Các bộ học này được lấy từ train, không chứa câu chấm O4. Đối chiếu cả hai checkpoint Yelp với 15 student. Không gộp điểm này vào trung bình chính giữa các task.

Sau khi xem các kết quả buộc chọn đến AG News, mở rộng kiểm tra seed 43 cho cả nguồn thắng trên 32 câu học theo điểm buộc chọn. Mỗi cặp chỉ tính một lần khi hai cách chọn trùng nhau. Đây là phân tích phụ để kiểm tra chênh lệch giữa sinh tự do và chấm xác suất nhãn, đặc biệt trên SST-2.

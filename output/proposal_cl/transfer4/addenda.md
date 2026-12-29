### Kiểm tra bổ sung, tách khỏi tiêu chí chính

Để kiểm tra ý nghĩa của head, chạy cùng cách chọn L2 trên backbone và LoRA hoán vị. Thêm hai biến thể phụ giữ cách tính trong o4_readout gồm linear chỉ học trên trạng thái đầu decoder và scores chỉ hiệu chỉnh vector điểm nhãn. Giữ nguyên residual trên nguồn đúng là baseline chính. Backbone dùng chung theo seed, thay đổi fold của CV. Tất cả chỉ phục vụ diễn giải, không chọn biến thể tốt nhất trên test.

Ở lần chạy thử đầu, kiểm tra nhất quán không qua khi độ dài chuỗi nhãn khác nhau. Đã sửa bằng cách đệm decoder đến cùng độ dài cho mọi ứng viên của một task, bỏ phần đệm khi chấm. Chạy lại toàn bộ từ trước khi đọc điểm. Giao thức trong plan.md không thay đổi.

### Phân tích thăm dò sau khi xem điểm head

Head residual có hai đầu vào. Học lại chính head này với trạng thái decoder và điểm nhãn lần lượt lấy từ backbone, nguồn thật hoặc xáo. Giữ cùng CV, chỉ xét N = 128. Đối chiếu từng cặp thật với T5 và thật với xáo thành hai bảng 2 × 2. Đây là can thiệp vào kênh đầu vào của bộ phân loại. Không thay activation trong T5, không tuyên bố định vị tri thức ở một tầng, không dùng kết quả để chọn phương pháp thắng.

### Đọc lại sau khi học tiếp, kiểm tra thăm dò sau khi có bảng chính

Dùng đúng LoRA cùng họ ở mốc 64/16 của cả bốn cặp. Đối chiếu với nguồn đó ở bước 0, không huấn luyện lại LoRA. Giữ 64 câu cuối trong bộ 128 riêng để học bộ đọc cho cả hai trạng thái, đánh giá trên toàn bộ 192 câu hoặc 56 ở CB. So cùng một thuật toán ở hai thời điểm. Phép đo chính của phần này là linear vì chỉ dùng h. Báo thêm head residual và forced không học head. Thêm việc áp thẳng trọng số linear học trên h cũ lên h mới để phân biệt thay đổi tọa độ đọc và thay đổi khả năng đọc khi khớp lại. Các nhánh sử dụng số mẫu tổng cộng khác nhau, nên đây là kiểm tra cơ chế, tách khỏi quyết định chính. Không chọn checkpoint hay sửa thuật toán sau khi xem phép thử.

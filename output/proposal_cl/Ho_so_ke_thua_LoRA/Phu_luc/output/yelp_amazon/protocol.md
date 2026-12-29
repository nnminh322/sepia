# Đề cương thí nghiệm Amazon với một teacher Yelp

## Câu hỏi

Mục tiêu là tách ảnh hưởng của số câu nhận KD và của cách chọn câu, trong cùng ngân sách trọng số KD. Lấy 50% làm so sánh chính vì lần trước SigRoute giao đúng 64/128 câu cho Yelp. Đối chiếu SigRoute 50% với random 50%, rồi so riêng từng cách 50% với 100% và 0%. Mức 25% và 75% thăm dò hình dạng đường cong. Không chọn tỷ lệ tốt nhất theo từng seed.

## Thiết kế

- T5-Large, prefix O4 cũ seed 7, chỉ LoRA Yelp cung cấp phân phối đích. Khóa 128 Amazon học và 192 câu chấm như lần A–G. Thêm 192 câu chấm mới từ phần train Amazon còn lại cho bốn nhánh chính 0%, 100%, ngẫu nhiên 50%, SigRoute 50%, dùng seed lấy mẫu 314159. Giữ tập mới ngoài lựa chọn teacher, trọng số và huấn luyện. Không dùng dev/test để chọn checkpoint.
- Năm seed student 7, 17, 27, 37 và 47. Seed 7 cho phép kiểm tra lại mốc cũ. Các seed thay khởi tạo LoRA, thứ tự minibatch, dropout và hoán vị random. Within seed, tất cả nhánh dùng chung initialization, batch và dropout. Cố định teacher, thống kê router và cách chia dữ liệu. Không coi năm lần chấm cùng mẫu là năm tập độc lập.
- Mọi nhánh dùng loss có giám sát của B trên đủ 128 mẫu. 0% là B. 100% chấm KD từ Yelp trên 128 câu, kể cả hai câu mà gate cũ không mở. Hai mốc dùng chung. Mỗi seed có 8 student khác nhau, tổng cộng 40 lần train với 2 epoch, batch 8, 32 bước LoRA+, lấy đúng bước cuối.
- Giữ nguyên một tập con ở cả hai epoch. Random xếp 128 mẫu theo một hoán vị duy nhất mỗi seed, không hoàn lại, không nhìn nhãn. Lấy 32, 64 và 96 mẫu đầu. SigRoute xếp giảm dần theo điểm rank 0 của Yelp trừ điểm cao nhất của các expert cũ còn lại. Chỉ cần thống kê đầu vào của các đối thủ, không dùng logits của chúng. Top 64 phải khớp chính xác mặt nạ Yelp ban đầu. Top 32 và top 96 là cách mở rộng theo ngân sách, vì SigRoute gốc không có tham số tỷ lệ. Không gán tên SigRoute gốc cho phiên bản cắt top-k này.
- Hai cách chọn dùng cùng công thức hệ số từng câu khi được chọn, bằng 0,5 × sigmoid(điểm Yelp trừ điểm Amazon) × κ của chính Yelp trên nhãn gold. Chuẩn hóa bằng một hằng số cho mỗi tập con để tổng hệ số sau chia batch trong một epoch bằng tổng của nhánh F cũ. Chia cho batch size 8 ngay cả khi một batch chỉ có vài mẫu KD. Không chuẩn hóa lại theo số câu nhận KD trong batch. Mặt nạ rỗng không có loss KD. Mọi mức lớn hơn 0 có ngân sách 1,068855338145324 mỗi epoch. Hệ số đặt trước KL được cân bằng, còn giá trị KL, gradient và các bước không có KD có thể khác. Không sử dụng hệ số hay logits của IMDb trên từng câu học, chỉ dùng tổng lịch sử làm chuẩn chung.
- EM greedy chuẩn hóa là chỉ số chính. Đọc thêm NLL, accuracy khi buộc chọn nhãn và tần suất nhãn. Dùng trung bình, SD mẫu và hiệu ghép cặp theo seed, số seed thắng/hòa/thua, khoảng t mô tả 95% trên năm hiệu, cùng điểm riêng từng seed. Các khoảng theo seed không bao gồm chọn bộ train, test, router hoặc teacher và không điều chỉnh đa so sánh. Xem thêm tập chấm mới và kết quả bỏ seed 7 để đánh giá tính ổn định. Không dùng các con số để suy trực tiếp ra 1,18 điểm trong paper.

## Bổ sung đánh giá, không thay đổi huấn luyện

Sau khi có kết quả hai seed 7 và 17 trên tập chính, trước khi chấm tập mới, mở rộng chấm tập mới cho 25% và 75% vì 25% có tín hiệu tích cực ở hai seed đầu. Giữ nguyên phân tích chính ở 50%. Các phép đo ở 25% và 75% có tính thăm dò. Dùng chính các trọng số đã huấn luyện, 192 câu mới đã được khóa trước khi xem kết quả hai seed này. Bốn nhánh 0%, 50%, 100% chạy trên cả 5 seed trước các nhánh bổ sung.

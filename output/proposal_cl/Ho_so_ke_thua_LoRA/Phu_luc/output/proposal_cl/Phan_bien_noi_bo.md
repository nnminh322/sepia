# Tự phản biện đề xuất chuyển giao giữa các nhánh LoRA cô lập

Ghi chú cho nhóm tác giả, đọc cùng [bản thảo](Ke_thua_LoRA.md). Các con số dưới đây lấy từ phân tích đã có trong dự án. Chưa có kết quả thực nghiệm cho phương pháp ở mục 7.

## 1. Nếu loại bỏ bộ định tuyến mới, bài còn đóng góp gì về forgetting?

Trong [phản hồi về SigRoute](../../submission/sigroute_openreview_reviews.md#L148), khi giữ nguyên expert và đặc trưng, thay một biến thể dựa trên EPI bằng SigRoute làm số lỗi nhận diện giảm từ 380 xuống 189, còn điểm cuối chuỗi chỉ tăng từ 81,30 lên 81,47. Đây là kết quả của hai router trên một cấu hình cụ thể. Nó cho thấy đếm lỗi nhận diện có thể đánh giá quá cao tác động của việc đổi router. Nó cũng chưa đo được mức quên vì thiếu mốc ngay sau khi học từng nhiệm vụ.

Ở một so sánh khác, từ Base sang Full, điểm tăng 1,24 khi tự định tuyến và 1,18 khi cấp đúng ID. Theo các số đã làm tròn, chênh lệch giữa hai mức tăng là 0,06 điểm. Phần 1,18 cho thấy quá trình huấn luyện đáng xem xét. Nó chưa chỉ ra nguồn nào đã truyền thông tin gì. Hai so sánh trên thay đổi các thành phần khác nhau nên không được cộng các mức tăng.

Bản thảo bảo toàn từng nhánh và đo phần thay đổi do cạnh tranh. Mệnh đề 1 là một đồng nhất thức dùng để quy nguyên nhân trong thiết kế này. Nếu reviewer yêu cầu một thuật toán mới chủ động giảm cạnh tranh khi thêm nhánh, bản thảo hiện chưa có đóng góp đó. Chỉ nên tuyên bố duy trì được lợi ích sau khi theo dõi cả điểm lúc mới học và điểm cuối khi tự định tuyến.

## 2. Vì sao rời bỏ distillation nhưng vẫn theo đuổi chuyển giao?

Trong [thử nghiệm Yelp → Amazon](../amazon_teacher/README.md), student đạt 41,94% khi học riêng và 43,28% khi nhận logits từ Yelp. Hoán vị logits giữa những mẫu cùng nhãn vẫn đạt 43,63%. Như vậy, chưa cần đúng cặp văn bản và logits để quan sát được mức tăng tương tự. Hoán vị vẫn giữ phân phối đầu ra theo lớp, nên kết quả còn tương thích với cả thông tin ở cấp lớp và tác dụng điều chuẩn. Không đủ căn cứ để kết luận KD chỉ là điều chuẩn.

[Phân tích O4 với 128 mẫu](../acquisition/README.md) gợi ý một câu hỏi hẹp hơn. Khi được học lại đầu phân loại, cho phép đọc thêm biểu diễn nguồn cải thiện trung bình 2,24 điểm trên 14 đích so với lựa chọn giữa encoder và decoder gốc. Bỏ bốn nhiệm vụ cảm xúc, hiệu còn 0,91 điểm với khoảng 95% có điều kiện từ −0,88 đến 2,58. Tên nguồn đã được chọn bằng checkpoint có ngân sách lớn hơn và phép đo biết ID. Đây là động cơ để xét khả năng tái sử dụng một phần của phép biến đổi. Từ đó đến giả thuyết về hướng gradient ban đầu của LLM vẫn còn một bước chưa được xác nhận.

## 3. Đâu là điểm mới khó bảo vệ nhất?

[Phép kiểm tra tuyến tính trước đây](../transfer_signal/README.md) cho 71,90% với đồng thuận gradient và 72,02% với cosine. Bản thảo không có cơ sở để dự đoán gradient luôn chọn nguồn tốt hơn. Ở mục 7, nhiệm vụ của gradient đã thay đổi. Hệ thống dùng nhãn đích để so sánh các mức ràng buộc lên **cùng một cập nhật**, trong đó phương án học độc lập có quyền chọn mọi hướng. Nếu đối chứng chỉ dùng dữ liệu đích đầy đủ hoặc một bộ nhớ ngẫu nhiên cùng chiều đạt kết quả tương tự, lập luận về giá trị của kinh nghiệm cũ sẽ yếu đi đáng kể.

Phần đáng bảo vệ nhất là quyết định ghi bộ nhớ. Trong [phân tích cùng decoder](../acquisition/decoder.csv), Yelp so với IMDb chênh −0,52 điểm trên chính Yelp nhưng +5,90 trên Amazon. Cả hai khoảng bất định đều chứa 0. Khi [cho chọn vị trí đọc](../acquisition/own.csv), dấu trên Yelp còn thay đổi. Do đó ví dụ này đặt ra câu hỏi về giá trị tương lai của một nhiệm vụ. Nó chưa chứng minh có lợi khi giữ hướng bị bỏ qua.

Phép phân biệt quyết định là giữ nguyên nhánh vừa học và chỉ thay nội dung ghi cho lần học sau. Nếu lợi ích tồn tại khi so với lưu hướng đã dùng nhưng biến mất sau khi cân bằng số chiều bằng hướng ngẫu nhiên, ta mới có bằng chứng về tác dụng của dung lượng. Nếu lợi ích chỉ đến từ nhiệm vụ đầu tiên, kết luận phù hợp là chuyển giao từ một nguồn mạnh. Chỉ khi những lần ghi về sau tiếp tục cải thiện việc học các đích mới ở ngân sách tương đương mới có cơ sở nói đến **tích lũy tri thức qua chuỗi**.

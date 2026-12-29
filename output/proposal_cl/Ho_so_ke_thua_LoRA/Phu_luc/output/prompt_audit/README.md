# Phân biệt task, chọn expert và học từ lịch sử

## Đã đo được gì?

Chạy `python3 output/sigroute/check_prompts.py` và `python3 output/prompt_audit/paired.py` từ thư mục sepia. Lệnh thứ hai cần NumPy và scikit-learn.

[Kiểm tra dòng đầu](../sigroute/check_prompts.py) nhận diện đúng 70.861/70.861 task ID của Long Sequence và 1.197/1.197 của SuperNI trong bản dữ liệu T5 cục bộ. Bảng tra được dựng từ train. Ở Long Sequence, COPA là task duy nhất không có câu lệnh cố định, nhận các mẫu còn lại. Phép thử dùng chuỗi thô trước tokenization, không chạy LLM. Nếu mỗi ID trỏ đúng expert, cùng checkpoint, prompt, cách giải mã tất định và cách chấm như oracle task ID, hai cách sinh sẽ cho cùng đáp án. Đây là suy luận có điều kiện, chưa chạy lại AP.

[Kiểm tra theo cặp](paired.py) dùng ba cặp có cùng tập nhãn. Trong mỗi cặp, chia train.json thành năm fold phân tầng theo nguồn dữ liệu. Fit TF-IDF unigram trên bốn fold. Chọn tâm có cosine cao nhất cho fold còn lại. Tính độ chính xác riêng từng nguồn trên tất cả dự đoán ngoài fold rồi lấy trung bình đều hai nguồn. Mức đoán ngẫu nhiên cân bằng là 50%. Không chạy T5, không đo AP, không dùng dev/test để chọn cấu hình.

| Phiên bản khi xây router → khi đánh giá | CB/MNLI | IMDb/SST-2 | Amazon/Yelp |
|---|---:|---:|---:|
| Gốc → gốc | 99,32 | 99,97 | 99,97 |
| Gốc → một diễn đạt khác cho từng task | 85,85 | 64,75 | 89,99 |
| Gốc → một câu lệnh chung cho cả cặp | 78,83 | 96,85 | 89,11 |
| Chung → chung | 84,42 | 99,53 | 94,79 |
| Bỏ instruction → bỏ instruction | 81,72 | 96,17 | 96,49 |
| Bỏ instruction, bỏ tên trường, giữ tối đa 24 từ đầu ở cả hai phía | 69,92 | 76,10 | 88,88 |

[Xem từng fold](paired.csv). So hàng 1 và 2 kiểm tra độ nhạy với cách viết mới. Mỗi task chỉ có một câu do người phân tích soạn, chưa đại diện cho mọi paraphrase. Hàng 3 và 4 phân biệt tác động của lệch train–test với khả năng phân biệt còn lại khi cùng chuẩn hóa cả hai phía. Hàng cuối thay đổi đồng thời độ dài và nội dung nên không tách riêng được từng tác động. Xác định đúng dataset không chứng minh hiểu ý định hay chọn được expert có đáp án tốt nhất.

## Thí nghiệm cần làm trên SigRoute thật

1. Cố định toàn bộ expert và prompt của nhánh sinh. Can thiệp riêng trên văn bản vào frozen router. Cache dự đoán của các expert cần so để đánh giá trên cùng câu hỏi.
2. Thử mẫu gốc, nhiều cách diễn đạt giữ nguyên nghĩa chưa gặp, instruction chung cho các cặp cùng schema và dữ liệu có format trường chuẩn hóa. So cả router dựng một lần và router dựng lại. Dùng điều kiện không instruction như chẩn đoán, tránh diễn giải nó là yêu cầu phục vụ nếu bài toán thiếu thông tin.
3. Với mỗi điều kiện, báo tỷ lệ đổi expert, độ chính xác task ID, AP, số đúng→sai và sai→đúng. Khi hai expert có thể thay nhau trả lời, đánh giá cả chi phí thật của việc đổi expert. So bảng tra, TF-IDF, prototype, EPI-style và SigRoute cùng bộ expert.
4. Dùng split từ train để phát triển. Các tệp dev/test cục bộ trùng nhau cho 30/30 task. Muốn đưa ra kết luận cuối cần xác nhận protocol các lần chạy và dùng tập giữ lại chưa tham gia chọn checkpoint.

## Phép kiểm tra transfer qua distillation

Long O4 theo [bảng rebuttal](../../submission/sigroute_openreview_reviews.md#L486), Geometry → Full tăng 0,67 điểm AP khi biết task ID và 0,69 khi chạy router. [Phản hồi về ba seed](../../submission/sigroute_openreview_reviews.md#L386) báo Full − Geometry trung bình +0,68, khoảng tin cậy 95% từ +0,38 đến +0,98. Đây là bằng chứng cho ích lợi của gói huấn luyện dưới cấu hình đó. Chưa đủ tách riêng thông tin do LoRA lịch sử cung cấp.

Ở cùng backbone, khởi tạo student, split và số token, đánh giá tại nhiều mức dữ liệu mới. So các nhánh sau.

- Student độc lập chỉ học task hiện tại. Giữ thêm Geometry làm đối chứng của paper.
- Cùng loss chưng cất, teacher là backbone chưa gắn LoRA. Cùng đầu vào và cách tính logit như teacher cũ.
- Teacher có LoRA lịch sử liên quan. Thử thêm LoRA từ lịch sử không liên quan, khớp lượng dữ liệu và chi phí huấn luyện nguồn nếu có thể.
- Trên phân loại, thêm soft target được làm trơn không cần teacher. Có thể hoán đổi vector xác suất giữa các mẫu cùng nhãn để phá thông tin riêng từng mẫu, giữ phân bố theo lớp.

Tách hai câu hỏi. Muốn đo giá trị riêng của phân bố trả lời teacher thì cố định teacher slot, mask và trọng số mẫu giữa các nhánh. Muốn đo giá trị của toàn bộ lịch sử thì phải bỏ cả thông tin lịch sử trong khâu chọn teacher và gate ở nhánh không lịch sử. Với nhánh thứ nhất, khẳng định “không lịch sử” sẽ sai nếu vẫn dùng gate tính từ expert cũ.

Báo điểm trên task mới khi cấp đúng expert trước, sau đó mới đo toàn hệ thống và chi phí giữ task cũ. Khớp số mẫu và báo thêm đối chứng khớp FLOPs có tính cả teacher. Nếu lịch sử thật giúp học nhanh hơn ở ít dữ liệu, đo số mẫu cần để đạt cùng chất lượng. Nếu teacher nền cho cùng kết quả, không gán phần tăng đó cho tri thức tích lũy từ chuỗi.

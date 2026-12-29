# Đánh giá lại bằng chứng về nhận diện task

[Phân tích gốc](../proposal_cl/Đánh%20giá%20hướng%20task%20representation%20cho%20routing.md) · [Script](check.py) · [SGD](sgd.csv) · [Các câu trùng khác intent](collisions.csv) · [MAMS và WNUT](paired_inputs.csv)

**Quyết định.** Giữ mean pooling và bộ đọc đơn giản làm chuẩn. Trước khi học trọng số pooling, phải chứng minh có tín hiệu đủ để phân biệt yêu cầu hiện tại với tín hiệu tương quan, và việc khai thác tín hiệu ấy cải thiện truy cập sau khi thêm đối thủ. Hiện chưa đủ cơ sở để lấy attention pooling làm đóng góp chính.

## Sửa lập luận

1. Attention chấm từng hàng bằng cùng w rồi cộng với trọng số softmax bất biến khi hoán vị hàng, nếu mask được hoán vị cùng. Cặp ma trận mới có cùng mean nhưng khác tập hàng, cho (0,761594, 0) và (0, 0). Đổi trật tự đầu vào trước encoder có thể làm thay đổi cả giá trị từng hàng. Ví dụ đại số chưa đo được T5.
2. Với hai tâm đối xứng ±(a,b) và covariance nội lớp chéo có phương sai u,v sau regularization, ở điểm xung đột (a,−b) Mahalanobis theo yêu cầu nếu a²/u > b²/v. Với a = 0,1, b = 0,9 và nhiễu đẳng hướng, miền thắng. Một miền/task không bảo đảm phương sai miền luôn nhỏ. Cần phân biệt trọng số của bộ phân lớp và đóng góp của từng tọa độ vào điểm trên một câu.
3. Khi hai quy tắc theo miền và theo yêu cầu đều đúng trên toàn bộ dữ liệu quan sát nhưng bất đồng ngoài đó, ID đơn thuần không xác định quy tắc nào cần học. Đây là trường hợp [underspecification](https://arxiv.org/abs/2011.03395). Có thể dùng prior của encoder, cấu trúc lượt thoại, nhiều miền hoặc cặp can thiệp. Đóng băng extractor giữ đặc trưng ổn định nhưng chưa bảo đảm argmax khi thêm ID. Cập nhật extractor cũng có thể an toàn nếu giữ được thứ hạng cũ.
4. Chọn rõ ID chuyên môn cần phục vụ, gồm phép quyết định và quy ước đầu ra. IMDb/SST-2 và Amazon/Yelp khác độ chi tiết nhãn. Nếu nhiều expert tương thích, đánh giá họ hợp lệ và đáp án cuối. Không cho router biết đáp án hoặc nhóm chuẩn lúc suy luận.

## Điều bảng 20 lượt chưa giải quyết

Các điểm 46,0 → 98,7 và 27,2 → 69,0 trong tài liệu chưa được tái lập ở đây. Cần code, split, kết quả từng lần, nhãn của từng câu ghép và cách tính số trung bình. Không gộp ảnh hưởng của seed, số task khởi đầu và thành phần các task đó. Không so trực tiếp Mahalanobis 15 ID với logistic hai lớp. Task chưa được dùng để học w có thể đã có prototype khi chấm. Đó là chuyển bộ trích sang ID mới có support. Nếu tạo cặp cần lưu thân câu của task cũ thì phải tính quyền truy cập ấy. Học chung trên khối đầu là một giao thức khởi tạo riêng.

Cần so trên cùng split và dữ liệu một thiết kế 2 × 2 giữa mean/attention và gốc/ghép chéo. Giữ cùng classifier, số ví dụ, số bước và quyền biết ranh giới. Chạy riêng từng mục tiêu khi đổi số ID. So thêm mã hóa riêng chỉ dẫn, pooling vị trí chỉ dẫn sau khi đọc toàn input, quy tắc vị trí và đối chứng lặp mẫu gốc. Đảo vị trí yêu cầu, giữ cùng ý nghĩa và kiểm tra từng cặp. Lợi ích biên của attention phải được đo ở cùng dữ liệu ghép. Nếu mô hình cần ranh giới để ghép, đưa ranh giới đó cho baseline ở train. Phân biệt có và không biết ranh giới ở test.

## Tính lại trên dữ liệu sẵn có

SGD dùng [quy trình v1](../access_v1/README.md) với 24 intent và 1.152 truy vấn chuyển intent trong 1.014 hội thoại. Chưa có LoRA riêng từng intent. Mean accuracy qua năm seed support với Mahalanobis. Mỗi điều kiện fit lại prototype và metric trên đặc trưng tương ứng. Đây là so sánh cả cách biểu diễn và bộ đọc đã fit. Các khung MAMS/WNUT do nhóm dựng, [thiết kế ở đây](../id_ext/README.md).

| Dữ liệu | Chỉ mã hóa câu hiện tại hoặc chỉ dẫn | Gộp toàn đầu vào | Đọc toàn bộ rồi gộp tại câu hiện tại hoặc chỉ dẫn |
|---|---:|---:|---:|
| SGD T5 | 67,90 | 49,38 | 74,03 |
| SGD MiniLM | 67,78 | 56,77 | 72,01 |
| MAMS T5 | 86,95 | 57,80 | 83,90 |
| WNUT T5 | 40,00 | 40,50 | 57,67 |

Có năm chuỗi giống nguyên văn nhưng mang nhiều ID trong test SGD, tổng 14 lượt. Ví dụ “Yes, that's right.” thuộc bốn intent. Hàm xác định chỉ nhìn chuỗi này và cùng danh sách ID đúng tối đa một trong bốn. Gộp các nhóm, trần trên 14 lượt là 5/14. T5 đọc gộp toàn đầu vào đạt 50% ở nhóm nhỏ này, còn đọc tại câu hiện tại sau contextualization chỉ đạt 17,14%. Trên 1.138 lượt còn lại, số tương ứng là 49,37% và 74,73%, so với 68,61% khi chỉ mã hóa câu hiện tại. Phân tích sau khi xem dữ liệu. Nhóm nhỏ không xác lập quy luật cho mọi hội thoại. Chênh lệch giữa hai cách đọc toàn đầu vào ở nhóm nhỏ chưa cô lập tác động riêng của pooling. Mặt khác, trong [access_v3](../access_v3/README.md), mức tăng 0,17–0,56 là replay trừ online của cùng gate. Nó không đo ích lợi của ngữ cảnh so với chỉ nhìn câu hiện tại.

## Phép thử quyết định

Giữ nguyên truy vấn cũ và điểm các ID cũ. So việc thêm ID được đề cập trong ngữ cảnh với thêm một ID đối chứng ghép cặp. Đo số câu đúng bị mất, đồng thời đo khả năng nhận ID mới để loại chiến lược ưu tiên nhánh cũ. [Đối chứng trước](../access_v1/matched.csv) cho thấy trên T5 Mahalanobis, mức thiệt thêm 8,96 điểm với pooling toàn câu đã biến mất khi chỉ pool vị trí query sau contextualization (−0,63). Đây là chênh lệch chuẩn hóa theo cặp ID trên 22 intent, khác mức accuracy toàn bộ. Cần so với cách đọc đơn giản đó và trung bình đều hai score của v3. Nếu không còn suy giảm đáng kể về đáp án hoặc hành động đúng, giữ routing làm baseline.

Chạy lại từ gốc dự án với `python3 output/representation_review/check.py`. Script chỉ đọc CSV và cache SGD ở `$AGWORK/access_v1/sgd_rows.json`, mặc định trong `~/Library/Caches/sepia-ag128`. Không huấn luyện lại, không chạy expert.

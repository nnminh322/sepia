# Diễn giải phép thử tỷ lệ KD

## Đối chứng và cách đọc

Mỗi student học cùng 128 review Amazon và luôn dùng loss giám sát của Geometry. Học từ Yelp được bật trên 0, 32, 64, 96 hoặc 128 câu. Tỷ lệ tính theo số câu nhận KL ít nhất một lần mỗi epoch. Mặt nạ không đổi giữa hai epoch. Tại 0% không có KD. Tại 100% hai cách chọn trùng nhau, nên hai mốc chỉ huấn luyện một lần trong mỗi seed. Có 40 checkpoint riêng biệt.

Bài toán đang kiểm tra **nên áp dụng cùng ngân sách KD lên bao nhiêu câu và chọn câu như thế nào**, với một nguồn lịch sử cố định. Các nhánh đều dùng thông tin hình học trong supervised loss. Cụ thể, random chỉ ngẫu nhiên hóa mặt nạ. Xác suất nhãn đúng của Yelp và độ gần với Yelp vẫn tham gia trọng số trong cả hai cách chọn. Kết quả không cô lập giá trị của toàn bộ geometry, cũng không phân biệt được KD từ lịch sử và regularization chung.

- Tái tạo điểm từ cache embedding của prefix O4, seed 7. Với Amazon chỉ fit trên 128 câu học. Xếp giảm dần theo chênh lệch điểm rank 0 của Yelp với đối thủ cũ có điểm cao nhất trong các nguồn còn lại. Top 64 **trùng đủ 64** dòng từng có teacher Yelp ở F. Dùng top 32 và 96 để mở rộng theo ngân sách. Không có teacher nào khác cung cấp soft target.
- Nhánh random lấy đầu một hoán vị cố định riêng theo từng seed. Tại 50%, số mẫu trùng với SigRoute là 31, 34, 28, 30 và 36 trên 64. Không có stratification theo nhãn. Chọn ngẫu nhiên chưa kiểm soát sự khác nhau về độ dài và nhãn của tập con.
- LoRA rank 8, alpha 32 trên 144 projection q/v của T5-Large. Hai epoch, 32 bước, 8 câu mỗi batch, lấy checkpoint cuối. Các seed 7, 17, 27, 37, 47 thay khởi tạo, dropout, thứ tự batch và hoán vị random. Cố định 128 câu, router cũ, teacher Yelp và hai tập chấm. Tất cả nhánh cùng seed dùng cùng chuỗi minibatch. [Thiết kế](protocol.md) · [Chạy lại](reproduce.md).

## Ngân sách KD

Câu có KD nhận hệ số thô 0,5 × độ gần Yelp × κ. Độ gần là sigmoid của chênh lệch điểm Yelp và Amazon. κ là trung bình nhân xác suất teacher gán cho các token gold, gồm EOS. Mỗi nhánh có KD được nhân một hằng số sao cho tổng hệ số sau chia batch trong một epoch bằng 1,068855338, lấy theo ngân sách thực của F cũ. Mẫu ngoài mặt nạ có hệ số 0. Mẫu được chọn có hệ số dương. Chia tổng KL có trọng số cho 8 trong mọi batch. Không chia theo số mẫu nhận KD trong batch. Toàn bộ logits được tính sẵn cho 128 câu và kiểm tra lại với forward Yelp thật. Giảm tỷ lệ mẫu ở đây chưa đo được mức tiết kiệm thời gian chạy teacher.

| Mặt nạ | Độ dài trung bình của câu được chọn, token | κ trung bình | Số bước không KD trên 32 | Phần KD trung bình trong loss |
|---|---:|---:|---:|---:|
| Random 25% | 165,3 | 0,675 | 4 | 0,147 |
| SigRoute 25% | 132,2 | 0,696 | 4 | 0,131 |
| Random 50% | 162,8 | 0,671 | 0 | 0,140 |
| SigRoute 50% | 139,9 | 0,661 | 4 | 0,138 |
| Random 75% | 160,1 | 0,657 | 0 | 0,147 |
| SigRoute 75% | 148,8 | 0,662 | 0 | 0,131 |
| Toàn bộ | 160,9 | 0,659 | 0 | 0,134 |

Bảng ghi trung bình năm seed. Vì batch nhóm theo độ dài, ưu tiên câu ngắn có thể làm KD vắng mặt ở một số bước. Hệ số tổng cân bằng vẫn cho giá trị KL và hướng gradient khác nhau. Gradient norm trước clipping lớn hơn 1 ở cả 1.280 bước, cùng ngưỡng clip 1 cho mọi nhánh. Vì vậy không thể quy chênh lệch cho duy nhất nội dung ngữ nghĩa của các câu được chọn. [Theo batch](batches.csv) · [Theo mẫu](scores_train.csv) · [Theo mặt nạ](coverage.csv).

## So sánh với vòng A–G

Nhánh 0% seed 7 tái lập B cũ với 77/192 câu đúng, trùng toàn bộ dự đoán và hai ma trận LoRA theo từng phần tử. Ở 50% SigRoute, seed 7 đạt 79/192. F cũ đạt 94/192. Dù 64 câu giao cho Yelp trùng nhau, F cũ còn dùng IMDb trên 62 câu và chia theo số gate mở trong từng batch. Trong thí nghiệm mới, Yelp là teacher duy nhất, mẫu ngoài mặt nạ bị bỏ khỏi KD và mẫu số cố định. Không dùng hiệu 15 câu để ước lượng riêng vai trò của IMDb hay của mẫu số. Tương tự, 100% lần này có 128 câu thay vì 126 câu của E.

## Bất định và giới hạn

Từng so sánh lấy hiệu EM trong mỗi seed, rồi lấy trung bình năm hiệu. SD phản ánh biến thiên theo seed student. Khoảng t mô tả 95% dùng 4 bậc tự do, có giả định về phân phối của hiệu và chưa điều chỉnh đa so sánh. Hai tập chấm đều có 192 câu và không giao nhau. Tập mới kiểm tra độ nhạy với câu chấm trên **cùng các mô hình**. Nó không bổ sung seed hoặc bộ 128 câu học khác. Các điều kiện 25% và 75% được bổ sung cho tập mới sau khi thấy hai seed đầu ở tập cũ, trước khi xem kết quả ở tập mới. Không chọn tỷ lệ tối ưu theo cực đại của bảng.

# Bao nhiêu mẫu Amazon nên nhận KD từ Yelp?

[So sánh tương tác](compare.html) · [Bảng theo seed](summary.csv) · [Chênh lệch ghép cặp](contrasts.csv) · [Quy trình và giới hạn](evaluation.md) · [Mã và tái lập](reproduce.md)

**Kết luận.** Không thấy lợi thế ổn định của việc dùng SigRoute chọn câu nhận KD. Mức 50% ngẫu nhiên đáng giữ làm đối chứng đơn giản. Chưa có đủ bằng chứng nói 50% là tối ưu, hoặc chọn một phần luôn tốt hơn dùng cả 128 câu. Không thể quy mức tăng oracle 1,18 điểm của cả paper cho cơ chế này từ một cặp task.

## Kết quả chính

40 student T5-Large với LoRA mới, một teacher Yelp đóng băng. Dùng cùng 128 review Amazon, 32 bước, 5 seed 7, 17, 27, 37, 47. Mỗi checkpoint được chấm trên hai tập rời nhau, 192 câu mỗi tập, cấp đúng task ID. Cột dưới là EM greedy trung bình ± SD theo seed, đơn vị phần trăm. 0% giữ supervised loss Geometry như B ở vòng A–G. 100% dùng Yelp trên cả 128 câu. Hai cách chọn trùng nhau ở hai mốc nên dùng chung student.

| Mẫu nhận KD | Ngẫu nhiên, tập cũ | SigRoute, tập cũ | Ngẫu nhiên, tập mới | SigRoute, tập mới |
|---|---:|---:|---:|---:|
| 0% · 0 | 44,79 ± 5,12 | 44,79 ± 5,12 | 46,25 ± 7,28 | 46,25 ± 7,28 |
| 25% · 32 | 47,08 ± 6,10 | **47,60 ± 6,27** | 48,13 ± 6,05 | 47,08 ± 6,45 |
| 50% · 64 | 46,56 ± 3,80 | 46,04 ± 5,24 | **49,90 ± 5,33** | 47,08 ± 6,36 |
| 75% · 96 | 46,15 ± 6,36 | 46,35 ± 4,67 | 45,94 ± 6,59 | 48,96 ± 3,47 |
| 100% · 128 | 45,83 ± 4,37 | 45,83 ± 4,37 | 48,13 ± 6,50 | 48,13 ± 6,50 |

Top 64 theo chênh lệch điểm Yelp với đối thủ cũ mạnh nhất khớp đúng 64 câu từng được giao cho Yelp. Các mức 25% và 75% mở rộng quy tắc này bằng cách lấy top 32 và top 96. Mức 50% là so sánh chính đã định trước. Đánh giá 25% và 75% trên tập mới được bổ sung sau khi xem hai seed đầu ở tập cũ, trước khi chấm tập mới, nên chỉ là thăm dò. [Đề cương](protocol.md).

## Mức chênh nào còn đứng vững?

Đọc nhánh đầu trừ nhánh sau. Hiệu EM trung bình tính bằng điểm phần trăm. Khoảng 95% theo phân phối t trên 5 hiệu ghép cặp mô tả biến thiên do seed, chưa tính việc lấy mẫu lại bộ dữ liệu hoặc điều chỉnh nhiều phép so sánh.

| So sánh | Tập cũ, hiệu [khoảng 95%] | Tập mới, hiệu [khoảng 95%] |
|---|---:|---:|
| SigRoute 50% − random 50% | −0,52 [−3,30 đến 2,26] | −2,81 [−9,94 đến 4,31] |
| SigRoute 50% − 100% | +0,21 [−2,78 đến 3,19] | −1,04 [−5,45 đến 3,37] |
| Random 50% − 100% | +0,73 [−0,89 đến 2,35] | +1,77 [−1,82 đến 5,36] |
| Random 50% − 0% | +1,77 [−0,80 đến 4,34] | +3,65 [−5,01 đến 12,30] |
| SigRoute 50% − 0% | +1,25 [0,27 đến 2,23] | +0,83 [−3,14 đến 4,81] |
| 100% − 0% | +1,04 [−1,24 đến 3,33] | +1,88 [−4,50 đến 8,25] |

**Chọn câu bằng geometry.** Ở 50%, random thắng SigRoute 3/5 seed trên tập cũ và 4/5 trên tập mới. NLL cũng thấp hơn ở random, lần lượt 0,5250 so với 0,5514 và 0,4928 so với 0,5211. Tuy vậy, khi bỏ seed 7, hiệu SigRoute trừ random là +0,39 ở tập cũ và −1,04 ở tập mới. Trong phân tích thăm dò, SigRoute 75% hơn random 75% 3,02 điểm trên tập mới nhưng chỉ 0,21 trên tập cũ. Không đủ cơ sở tuyên bố hai quy tắc tương đương hay một quy tắc luôn thắng.

**Giảm số mẫu KD.** Random 50% hơn 100% về điểm trung bình ở cả hai tập, thắng lần lượt 4/5 và 3/5 seed. Khi bỏ seed 7, mức hơn vẫn dương ở cả hai tập, +0,52 và +1,17 điểm. Tuy vậy, khoảng theo seed vẫn bao gồm 0. Tỷ lệ đứng đầu thay đổi khi đổi tập chấm. Ở 25%, SigRoute từ hơn 100% 1,77 điểm trên tập cũ chuyển thành kém 1,04 điểm trên tập mới.

**Giá trị lịch sử.** Random 50% hơn mốc 0% 3,65 điểm trên tập mới, trong đó riêng seed 7 tăng 28/192 câu đúng. Trung bình bốn seed còn lại chỉ tăng 0,91 điểm. Tất cả điều kiện dương đều dùng Yelp. Không có đối chứng backbone cùng mặt nạ trong thí nghiệm này nên chưa thể tách hiệu ứng kiến thức cũ và regularization.

## Hệ số được kiểm soát đến đâu?

Chỉ dùng logits Yelp. Mỗi mẫu được chọn nhận trọng số tỷ lệ với độ gần Yelp và mức teacher hỗ trợ nhãn đúng. Mọi nhánh có KD đều dùng tổng hệ số sau khi chia batch 1,068855338 mỗi epoch. Mốc không KD có tổng bằng 0. Tỷ lệ, độ dài câu và vị trí cập nhật cùng ảnh hưởng tới KL thực tế. Ví dụ ở 50%, SigRoute chọn câu trung bình 139,9 token so với 162,8 ở random. Với minibatch nhóm theo độ dài, SigRoute có 4/32 bước không có KD, trong khi random có 0/32 trên cả năm seed. Cache đã tính logits đủ 128 mẫu, do đó chưa đo được mức tiết kiệm thời gian suy luận teacher. Xem [kiểm soát chi tiết](evaluation.md), [mặt nạ](coverage.csv) và [kết quả theo batch](batches.csv).

## Khuyến nghị nghiên cứu

Giữ random 50% làm baseline và 100% làm mốc. Không dùng kết quả này để bảo vệ claim chọn mẫu theo geometry hoặc công bố một tỷ lệ KD tối ưu. Phép thử tiếp theo có khả năng phân biệt nguyên nhân tốt hơn là lặp lại trên các bộ 128 câu khác, so random với SigRoute khi cả hai phải chọn cùng số câu trong từng minibatch, rồi thay Yelp bằng backbone trên cùng mặt nạ. Khi đó có thể tách ảnh hưởng lịch cập nhật, nội dung câu và giá trị riêng của teacher cũ.

## Kiểm tra

Đã xác nhận đủ 40 checkpoint và 15.360 dự đoán, gồm 384 input chấm duy nhất. Đối chứng 0% seed 7 khớp từng trọng số và dự đoán với nhánh B cũ. 128/128 logits theo mẫu trong cache khớp khi chạy lại LoRA Yelp. [Log](logs/) · [Checkpoint](weights/) · [Tập chấm cũ](predictions/) · [Tập chấm mới](confirm/) · [Điểm từng lượt](runs.csv) · [Theo nhãn](by_label.csv).

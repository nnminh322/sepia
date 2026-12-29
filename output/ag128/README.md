# SigRoute trên 128 mẫu mỗi task

[So sánh tương tác](compare.html) · [Điểm từng nhánh](scores.csv) · [Chênh lệch và khoảng 95%](contrasts.csv) · [Thiết kế đã khóa](protocol.md) · [Chạy lại](reproduce.md)

**Câu trả lời ngắn.** Trong pilot này, thêm KD từ lịch sử vào Geometry tăng ròng 22 câu đúng trên 576. Hoán vị teacher theo mẫu vẫn tăng 23 câu. Chưa có căn cứ quy mức cải thiện cho thuật toán chọn đối thủ. Có tín hiệu có lợi khi dùng expert cũ, nhưng chưa tách được tác dụng của thông tin đã học khỏi regularization. Mức độ tập trung ở một task và một nguồn trong từng task là phát hiện đáng điều tra tiếp.

## 1. Đo trực tiếp năng lực expert mới

Ba lần quay lại các mốc ngay trước khi RTE, Amazon và MultiRC xuất hiện trong Long O4, dùng chính LoRA cũ seed 7. Khởi tạo lại LoRA đích, gắn trên 144 projection q/v của T5-Large. Mỗi nhánh học đúng 128 mẫu, 32 bước, hai epoch. Chấm greedy EM trên 192 mẫu riêng mỗi task, ép dùng đúng LoRA vừa học. Không có sai số do nhận diện task. Các con số dưới đây là phần trăm, trung bình đều ba task.

| Nhánh | Amazon | RTE | MultiRC | Trung bình | Đúng / 576 | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| A · CE | 41,15 | 79,69 | 72,40 | 64,41 | 371 | 0,291 |
| B · Geometry | 40,10 | 80,21 | 70,83 | 63,72 | 367 | 0,307 |
| C · B + KD backbone, cân hệ số | 42,19 | 81,77 | 71,35 | 65,10 | 375 | 0,345 |
| D · B + teacher cũ ngẫu nhiên | 45,31 | 80,73 | 71,35 | 65,80 | 379 | 0,295 |
| E · B + teacher cũ cố định | 41,15 | 80,73 | 70,31 | 64,06 | 369 | 0,310 |
| F · B + KD SigRoute | 48,96 | 80,73 | 72,92 | 67,53 | 389 | 0,278 |
| G · B + hoán vị teacher của F | 49,48 | 81,77 | 71,88 | 67,71 | 390 | 0,287 |
| C0 · KD backbone, hệ số gốc | 45,83 | 76,04 | 72,40 | 64,76 | 373 | 0,283 |

Không có câu nào sinh ngoài tập nhãn hoặc chạm trần 12 token trong A–G. Khi buộc chọn giữa các chuỗi nhãn bằng log likelihood, F đạt 67,71% và G đạt 68,23%. Đây là phép đo phụ. Sai ID và sai định dạng không giải thích chênh lệch trong bảng.

## 2. Dữ liệu ủng hộ phần nào của method?

Mỗi dòng lấy nhánh đầu trừ nhánh sau. “Thêm” là số câu nhánh đầu đúng khi nhánh sau sai. “Mất” là chiều ngược. Khoảng 95% bootstrap ghép cặp, phân tầng theo task, 10.000 lần. Khoảng đo bất định lấy mẫu đánh giá khi đã cố định các checkpoint. Chưa tính biến thiên seed, tập train hay thứ tự, chưa điều chỉnh đa so sánh.

| Hiệu | Thêm | Mất | Δ EM, điểm % | Khoảng 95% |
|---|---:|---:|---:|---:|
| F − B | 58 | 36 | +3,82 | [0,52 đến 7,12] |
| F − C | 48 | 34 | +2,43 | [−0,52 đến 5,56] |
| F − C0 | 41 | 25 | +2,78 | [0,00 đến 5,56] |
| F − G | 21 | 22 | −0,17 | [−2,43 đến 2,08] |
| F − E | 55 | 35 | +3,47 | [0,35 đến 6,77] |
| F − D | 37 | 27 | +1,74 | [−1,04 đến 4,51] |
| B − A | 18 | 22 | −0,69 | [−2,78 đến 1,39] |
| F − A | 53 | 35 | +3,13 | [0,00 đến 6,25] |
| G − B | 56 | 33 | +3,99 | [0,87 đến 7,12] |

**KD có tín hiệu.** Trên Amazon, F hơn B 17 câu, RTE hơn 1 và MultiRC hơn 4. Nếu chỉ đọc RTE và MultiRC, chênh lệch còn 5/384, tương ứng 1,30 điểm. NLL của F thấp hơn B ở cả ba task, chênh lệch trung bình −0,0294. B thấp hơn A về EM ở hai trong ba task. Không tái hiện được lợi ích riêng của gói Geometry ở đây.

**Giá trị của lịch sử chưa được xác nhận chắc chắn.** F cao hơn C về EM nhưng khoảng chênh lệch bao gồm 0. F có NLL thấp hơn C trung bình 0,0669, khoảng 95% cho hiệu NLL F−C là [−0,0852 đến −0,0493]. NLL đo mức xác suất dành cho nhãn đúng, có thể thay đổi khi số câu đúng không đổi. C cũng nhận hình học từ lịch sử và hệ số cân bằng dựa trên F. F−C kiểm tra nguồn cung cấp phân phối KD trong một giao thức ghép trọng số. Không có nhánh nào tự nó nhận diện toàn bộ giá trị nhân quả của lịch sử.

**Chưa chứng minh lợi ích của ghép theo input.** G vẫn có các expert cũ, mask, proximity và cùng tần suất chọn từng nguồn như F. Chỉ số teacher được hoán vị giữa các dòng qua gate. G chạy teacher đó trên chính input đang học và tính lại κ. Vì vậy F gần G làm yếu lập luận về chọn teacher theo mẫu, nhưng không chứng minh lịch sử vô ích. Khoảng F−G còn rộng, chưa thể khẳng định tương đương. E thắng về κ trong pilot trước nhưng không có lợi thế tương tự ở EM của student.

## 3. Thực tế teacher nào được dùng?

| Task | Qua gate | Teacher chiếm nhiều trọng số nhất trong F | Số mẫu nhận teacher này | Tỷ trọng hệ số KD |
|---|---:|---|---:|---:|
| Amazon | 126/128 | Yelp | 64 | 99,77% |
| RTE | 128/128 | CB | 99 | 99,02% |
| MultiRC | 108/128 | BoolQ | 93 | 98,59% |

[Tỷ trọng](teacher_mass.csv) tính từ tổng 0,5 × proximity × κ trong 128 mẫu, trước khi nhân KL hoặc chia cho số mẫu có gate trong batch. Nó không đo gradient. Trong Amazon, IMDb được chọn 62 lần nhưng nhận 0,235% tổng hệ số. Ở G, Yelp vẫn nhận 99,79%. E dùng Yelp lên toàn bộ 126 câu qua gate, còn F và G thực tế nhấn mạnh hai tập con khác nhau. Điều này gợi ý cần kiểm tra **dùng một nguồn mạnh trên một phần dữ liệu**. Các nhánh hiện tại chưa cô lập nguyên nhân đó.

E chọn teacher có κ trung bình cao nhất trên 12 ví dụ đầu qua gate trong 128 mẫu. Nguồn được chọn là MNLI cho RTE, Yelp cho Amazon, BoolQ cho MultiRC. D chọn ngẫu nhiên trong tập nguồn đủ điều kiện. Có 4 nguồn ở RTE, 2 ở Amazon và 3 ở MultiRC. Bộ kiểm tra tính sẵn logits trên dữ liệu học để loại nhiễu giữa các nhánh. Đây không phải số đo latency khi triển khai.

## 4. Kiểm tra độ nhạy

**C0.** Đối chứng bổ sung dùng backbone với hệ số gốc. Khi cân tổng hệ số KD với F, C phải nhân 254,99 trên Amazon, 8,13 trên RTE và 0,81 trên MultiRC. Trên Amazon, C và F có cùng hệ số trung bình 0,0654. [Phần loss KD thực tế](train_summary.csv) trung bình tương ứng là 0,283 và 0,118. C0 chỉ có loss KD trung bình 0,00155 nhưng EM của C0 trên Amazon vẫn cao hơn B 11 câu. F hơn C0 6 câu. Ở mức ba task, khoảng 95% cho F−C0 chạm 0, còn hiệu NLL chỉ −0,0051 [−0,0176 đến 0,0074]. Hiệu NLL F−C không bền khi đổi cách cân. Một lần huấn luyện có thể nhạy với nhiễu nhỏ trong cập nhật. Không thể đồng nhất cân hệ số với cân gradient.

**H, chỉ trên Amazon.** Đây là kiểm tra thăm dò sau khi đã thấy kết quả A–F. Giữ chỉ số teacher, trọng số từng mẫu của F và cách tính CE. Hoán vị logits của 126 mẫu qua gate sao cho mỗi mẫu nhận phân phối từ một câu khác cùng teacher, cùng nhãn và chuỗi token đích. Khi đó, phần tín hiệu riêng cho câu trong soft target bị thay đổi, còn κ vẫn là κ gốc của người nhận. Cách làm này khác G, vốn thay teacher rồi dùng teacher đó chấm đúng câu đang học.

| Amazon | EM | Đúng / 192 | NLL |
|---|---:|---:|---:|
| F, teacher được chọn trên chính câu hiện tại | 48,96% | 94 | 0,4718 |
| G, teacher hoán vị chấm trên câu hiện tại | 49,48% | 95 | 0,4702 |
| H, giữ teacher và trọng số, đổi logits trong nhóm | 41,15% | 79 | 0,4704 |

F hơn H 15 câu ròng, gồm 39 câu được sửa và 24 câu bị mất, chênh lệch +7,81 điểm [−0,52 đến 16,15]. NLL gần như bằng nhau. [Theo nhãn](classes.csv), F hơn H 22 câu ở `very positive`, 14 ở `neutral` và 3 ở `very negative`, nhưng mất 18 câu ở `positive` và 6 ở `negative`. Vì vậy, thay đổi quy tắc chọn nhãn có thể giải thích một phần chênh lệch. Còn khả năng student hưởng lợi từ phân phối teacher phù hợp với câu, nhưng H cũng làm thay đổi tương quan giữa κ gốc và độ tự tin của các logits được hoán vị. Chưa thể kết luận student đã tiếp thu tri thức ngữ nghĩa của Yelp. [Bảng Amazon](amazon_detail.csv) · [Hiệu ghép cặp](amazon_placebo_contrasts.csv).

## 5. Phạm vi kết luận

- [+1,18 điểm trong rebuttal](../../submission/sigroute_openreview_reviews.md#L484) là chênh lệch oracle Base→Full trên toàn bộ Long O4, gồm cả +0,51 Geometry và +0,67 khi thêm KD theo các số làm tròn. Phép thử này chỉ có 3 task, 128 mẫu, một seed, 32 bước, CE giảm theo mẫu nhất quán và không chọn checkpoint tốt nhất. Chênh lệch F−A không thể dùng để phân bổ chính xác 1,18 điểm ấy.
- Dev và test cục bộ trùng nhau. Dùng lại train.json để lập hai phần rời nhau, không sử dụng test để chọn cấu hình. Mỗi mẫu chấm là một nhóm riêng. Với MultiRC, mỗi đoạn văn chỉ lấy một câu. 42/128 câu học và 56/192 câu chấm dài hơn 512 token. Trên 136 câu chấm đủ văn bản, F đúng 115 và B đúng 112. Trên 56 câu bị cắt, F đúng 25 và B đúng 24. Kết quả chính giữ cả hai.
- Ba bài là ba thí nghiệm dùng các prefix cũ độc lập. Không thay checkpoint lịch sử bằng student 128 mẫu đã huấn luyện. Kiểm tra input chấm với train của các teacher đủ điều kiện và với test của chính task cho thấy không trùng nguyên văn sau khi chuẩn hóa hoa thường và khoảng trắng. Không loại trừ diễn đạt gần trùng hoặc rò rỉ ở cấp dữ liệu tiền huấn luyện.
- [Kiểm tra implementation](model_check.json) và [đối chiếu loss](loss_check.json) được thực hiện trên những batch nhỏ. MLX dùng bfloat16 cho T5 và fp32 cho AdamW, teacher eval, logits lưu float16. Đây là một implementation riêng cho pilot, không phải chạy lại nguyên xi trainer của paper.

## 6. Quyết định nghiên cứu

Giữ KD như một giả thuyết có thể kiểm chứng. Tạm bỏ claim ghép teacher theo từng mẫu bằng geometry. Kiểm tra nhỏ nhất tiếp theo là dùng một nguồn cố định duy nhất, với cùng tỷ lệ mẫu thật sự nhận KD, đối chiếu phân phối đúng câu với hoán vị cùng nhãn, và đối chiếu backbone cùng ngân sách. Lặp lại trên nhiều seed và các tập 128 mẫu khác, giữ A, B, F và G để định vị kết quả. Báo EM, NLL và số câu đúng theo nhãn. Chỉ quy lợi ích cho lịch sử khi lợi thế so với backbone và đối chứng hoán vị lặp lại trên dữ liệu mới. Để giải thích trực tiếp bảng oracle gốc cần chạy lại giao thức đủ task và ngân sách của paper, tách dev khỏi test.

Đã lưu 25 [checkpoint student](weights/), 21 nhánh chính, 3 nhánh C0 và một H. [Nhật ký tổng hợp](train_summary.csv) bao gồm A–G và C0. Xem [log H](amazon-7-H.json) riêng. Từng tệp CSV có SHA-256 checkpoint để đối chiếu.

# Bằng chứng thăm dò cho nhận diện yêu cầu

[Phân tích và đề xuất](README.md) · [Đối chiếu tài liệu](reading.md) · [Kiểm tra kết quả bằng mã](validate.py)

Tất cả điểm là %. Các lần viết lại dùng chung nội dung. 96 thân câu với tám khung và hai yêu cầu tạo 1.536 lượt, nhưng chỉ có tám khung và 96 thân câu. Số khung mới là giới hạn nghiêm trọng nhất. Không gộp chỉ số giữa các thử nghiệm. Các phần bổ sung được thiết kế sau khi đã thấy phần trước, không xem chúng là một test xác nhận duy nhất.

## 1. Có gì bị mất khi nén thành một vector?

[Thiết kế](protocol.md) · [Các chỉ dẫn](queries.csv) · [Kết quả theo phương pháp](summary.csv) · [Từng khung](frames.csv) · [Dự đoán](choices.csv)

Dùng T5-Large đóng băng. Trên mỗi thân MNLI đặt hai yêu cầu có cùng tập token kèm số lần xuất hiện, tên của hai quan hệ trao đổi vị trí. Cả hai đều trả lời Yes/No. Hai endpoint kiểm tra entailment và contradiction trên dự đoán ba lớp từ cùng một LoRA MNLI đã học 128 mẫu. Các thân dùng cho router khác 128 mẫu của LoRA. Mỗi lần suy luận chỉ nhận một truy vấn trừ các dòng swap. Hai endpoint này là hai cách đọc có chủ ý. Phần 5 dùng hai LoRA thật độc lập.

128 thân để fit, mỗi thân một cặp, chia đều cho bốn khung. 96 thân chấm gồm 32 entailment, 32 contradiction, 32 neutral. Với neutral cả hai câu đều No. Câu trả lời đo ở từng endpoint cố định theo ba seed của LoRA 7, 27, 47. Quyết định router không phụ thuộc seed LoRA. Train và test giữ Yes/No, không cấp nhãn quan hệ thật của cặp văn bản cho router.

| Đặc trưng và bộ đọc | Khung cũ, đúng yêu cầu | 8 khung mới, đúng yêu cầu | Khung mới, đúng cả cặp | Khung mới, EM |
|---|---:|---:|---:|---:|
| Trung bình token trước encoder và tuyến tính | 50,00 | 50,00 | 0,00 | 62,85 |
| TF-IDF 1–3 gram chỉ trên instruction | 100,00 | 50,00 | 25,00 | 65,19 |
| SigRoute trên trung bình tầng 24 toàn câu | 59,90 | 52,02 | 5,60 | 63,80 |
| Residual không gian con hạng 32, cùng vector | 85,29 | 56,12 | 14,97 | 67,80 |
| Mahalanobis một tâm, cùng vector | 85,42 | 62,76 | 26,95 | 70,62 |
| MLP 32 ReLU, cùng vector | 85,55 | 61,98 | 25,78 | 70,12 |
| Mahalanobis trung bình riêng vùng instruction | 100,00 | 75,13 | 50,65 | 76,43 |
| Tuyến tính trên hiệu hai cụm tên quan hệ | 100,00 | 87,50 | 75,00 | 81,60 |
| Chọn đúng endpoint theo thiết kế | 100,00 | 100,00 | 100,00 | 86,81 |

*Chú ý* — thông tin bổ sung không bằng nhau. Vùng instruction cần ranh giới phần chỉ dẫn. Hiệu hai cụm cần biết vị trí của cả hai tên theo thứ tự cố định entailment trừ contradiction, bất kể câu hỏi nhắm tới tên nào. Các mô hình dùng đặc trưng ngữ cảnh vùng instruction vẫn đã đọc toàn bộ input vì T5 là encoder hai chiều. MLP dùng trung bình xác suất ba lần khởi tạo. Subspace hạng 32 tại tầng 24 và tầng 18, chỉ fit 128 câu mỗi nhánh. Không coi đây là tái lập đầy đủ GeoRoute. Mahalanobis một tâm không dùng tâm lớp của EPI.

**Điểm 87,50 không trải đều.** Trên sáu khung diễn đạt trực tiếp, probe tuyến tính từ hai cụm đạt 100% mỗi khung. Hai khung chọn theo thứ tự đạt 50% mỗi khung. Chấm cả cặp cùng đúng loại được nhiều chiến lược chọn một nhánh cố định. Với một số khung, luôn lấy tên đứng đầu lại có thể giải đúng cả cặp. Vì thế còn cần khung đảo vị trí tương ứng.

## 2. Thay đổi vị trí, từ vựng và mức giám sát

[Thiết kế bổ sung](stress.md) · [Điểm theo khung](stress_scores.csv) · [Các chỉ dẫn](stress_queries.csv)

Thêm 36 thân khác, 12 câu mỗi lớp. Attention một truy vấn có hai hàm tuyến tính từ trạng thái từng token. Hàm thứ nhất cho trọng số pooling qua softmax, hàm thứ hai cho bằng chứng về task, học bằng cross-entropy. Không cần span ở test. Một đối chứng khác được học thêm vị trí đúng từ train. Mô hình này chỉ đọc đầu ra encoder, không diễn giải trọng số của attention bên trong T5.

| Cách đọc | Lặp 8 khung | 4 khung chỉ rõ tiêu chí | 4 khung dùng tham chiếu | 2 khung nêu một tên | 4 khung không nêu tên |
|---|---:|---:|---:|---:|---:|
| SigRoute toàn câu | 52,43 | 54,86 | 50,00 | 52,08 | 50,35 |
| Mahalanobis vùng chỉ dẫn | 77,26 | 83,68 | 52,08 | 88,19 | 53,12 |
| Attention toàn câu, chỉ ID | 87,50 | 75,00 | 51,74 | 74,31 | 50,00 |
| Attention toàn câu, thêm span lúc fit | 87,50 | 73,61 | 50,00 | 100,00 | 49,31 |
| Tuyến tính trên hai cụm có sẵn | 87,50 | 75,00 | 50,00 | — | — |
| Hướng vai trò và hoán đổi hai tên | 87,50 | 100,00 | 50,00 | — | — |

Ở dòng cuối, học một vector trung bình của cụm được hỏi trừ cụm bị loại. Đo chênh lệch giữa điểm trên truy vấn và điểm trên truy vấn hoán đổi tên. Chẩn đoán này tốn hai cách mã hóa và biết vị trí tên. Trên bốn khung tham chiếu, nó đạt lần lượt 100, 0, 100, 0. Đây là mẫu hình phù hợp với thiên hướng chọn vị trí đầu tiên, không phải khả năng xử lý đúng “former/latter” hoặc “A/B”. Một probe không có chỗ để áp dụng khi tên vắng mặt được ghi là không áp dụng.

## 3. Thêm ngữ nghĩa vào các ví dụ, giữ số lượt fit

[Thiết kế](coverage.md) · [Điểm](coverage_scores.csv) · [Ví dụ](coverage_queries.csv)

Mỗi điều kiện dùng 128 thân train và bốn cặp khung. Điều kiện “nghĩa” diễn giải bằng chứng mà quan hệ yêu cầu, không gọi tên entailment/contradiction. Test trên thêm 36 thân khác với bốn nhóm cách hỏi. Một nửa dùng quan hệ tất yếu, nửa kia dùng bất khả. Cùng một phán đoán có hai cách diễn đạt đối ngẫu trong phạm vi logic hai trị. Nhãn neutral không đồng nghĩa với contradiction.

| Cách huấn luyện attention vùng instruction | Khung hỏi tự nhiên đã xem ở phần 2 | Tất yếu | Bất khả | Đúng cả bốn |
|---|---:|---:|---:|---:|
| Chỉ dùng tên | 50,35 | 50,00 | 50,00 | 0,00 |
| Chỉ dùng diễn giải | 90,28 | 100,00 | 35,07 | 0,00 |
| Hai khung mỗi loại | 97,22 | 99,65 | 50,00 | 0,00 |

Khung tự nhiên ở cột đầu là kiểm tra thăm dò đã biết. Hai cột giữa trên nhóm mới. Điểm cuối rất nghiêm, một lỗi bất kỳ trong bốn câu khiến cả nhóm trượt. Định dạng mới và cách hỏi phủ định cùng thay đổi. Chưa thể gán toàn bộ suy giảm cho riêng một token.

## 4. Thành phần nghĩa, tương tác và geometry

[Thiết kế](factors.md) · [Kết quả](factor_scores.csv) · [Đo hình học](factor_geometry.csv) · [Khung mới](factors_queries.csv)

Dùng các nhóm bốn câu của phần 3 làm dữ liệu gắn nhãn mới. Phần 4 không còn là phép chấm trên test cũ theo giao thức phần 3. Bốn dạng cho cùng một cặp văn bản là bắt buộc đúng, bắt buộc sai, không thể sai và không thể đúng. Hai biến xác định task là toán tử ngoài và cực tính của mệnh đề bên trong. Bảng logic cho trước là XOR khi lần lượt quy ước 0/1 cho tất yếu/bất khả, dương/âm và entailment/contradiction.

| Tách dữ liệu, dùng trung bình vùng chỉ dẫn | Logistic trực tiếp | Kernel bậc hai | MLP | Hai logistic rồi XOR có giám sát nhân tố |
|---|---:|---:|---:|---:|
| Đổi thân, giữ khung | 94,44 / 84,72 | 94,44 / 84,03 | 100 / 100 | 100 / 100 |
| Đổi thân, để riêng một họ từ chỉ cực tính và khung chứa nó | 52,43 / 1,39 | 52,26 / 1,39 | 59,72 / 13,19 | 61,98 / 15,28 |
| 36 thân khác và 4 khung ngoài, có hai cặp từ chỉ cực tính từng gặp | 71,70 / 8,33 | 76,39 / 11,81 | 82,99 / 40,97 | 81,77 / 45,14 |

Mỗi ô là đúng từng yêu cầu / đúng trọn nhóm bốn. Không so độ khó trực tiếp hai dòng cuối. Dòng cuối huấn luyện trên nhiều khung hơn và còn từ vựng cũ. Trong đó, từng bộ đọc riêng đạt 82,64% cho toán tử và 85,94% cho cực tính. Quy tắc XOR dùng thêm nhãn và kiến thức đúng do người thiết kế cấp. Không vượt MLP về accuracy từng câu. MLP bật cảnh báo hội tụ ở một số fold ban đầu, nên đã tăng giới hạn từ 500 lên 3.000 vòng rồi chạy lại toàn bộ phần 4, giữ nguyên mô hình, không còn cảnh báo. [Bản 500 vòng](factors_500.csv) để so độ nhạy.

**Kiểm tra hình học.** Với từng thân và khung, cố định toán tử và lấy hiệu vector khi đổi mệnh đề dương thành âm. So cosine giữa hai hiệu ứng với hai toán tử. Trên bốn khung ngoài, trung bình qua nội dung lần lượt 0,612, 0,515, 0,549, 0,491. Đổi cực tính vẫn đẩy biểu diễn theo hướng tương tự dù phép nhận diện cần đổi sang hai phía trái ngược. 

Ở từng nhóm bốn điểm, sau khi trừ tâm, phân rã thành ba hiệu ứng theo thiết kế cân bằng 2 × 2. Thành phần tương tác lấy hiệu của hai đường chéo trong bảng logic, chia bốn. Tỷ lệ bình phương chuẩn của tương tác trên tổng bình phương chuẩn ba thành phần lần lượt 6,65%, 6,32%, 9,20%, 7,66%. Mức này phụ thuộc hệ tọa độ và metric, không phải hàm lượng thông tin. Một tín hiệu năng lượng nhỏ vẫn có thể phân lớp tốt. [Hướng trung bình theo từng khung ở phần 1](geometry.csv) cũng cho thấy độ ổn định trong khung và giữa các khung khác nhau.

## 5. Đối chiếu trên hai LoRA O4 thật

[Thiết kế](field.md) · [Từng chỉ dẫn](field_queries.csv) · [1.280 lượt sinh](field_decode.csv) · [Kết quả](field_scores.csv) · [Khoảng bootstrap](field_bounds.csv) · [Kiểm tra xuyên task](cross.md)

BoolQ và MultiRC dùng cùng các từ True/False. Hai LoRA lịch sử O4 seed 7 được chạy nguyên trạng, giải mã greedy trên chính truy vấn. Router chỉ có hai lựa chọn. Mỗi nhánh fit bộ định tuyến từ 128 input. Ở điều kiện gốc, dùng dữ liệu và Definition cũ. Ở điều kiện ghép cặp, dùng 64 thân BoolQ train mới với hai candidate Yes và No, mỗi bản được hỏi theo hai mục tiêu. Đây là thay đổi cả dữ liệu lẫn câu dẫn, chưa thể quy hiệu ứng riêng cho ghép cặp.

Đánh giá 64 thân BoolQ test với hai candidate, hai nhiệm vụ và hai khung mới. Hỏi bản thân câu hỏi có đáp án Yes hay không, hoặc candidate có đúng hay không. Candidate No khiến hai gold ngược nhau. Candidate Yes khiến hai gold giống nhau. Cả hai câu luôn có cùng tập đầu ra. Gán BoolQ cho mục tiêu thứ nhất và MultiRC cho mục tiêu thứ hai theo chức năng dự kiến. Đây là phép chuyển miền có chủ ý cho MultiRC, chưa có bằng chứng nó tối ưu cho Yes/No candidate.

| Quy tắc | Đúng nhánh dự kiến trên 512 lượt | Đúng cả hai nhánh trên 256 cặp | EM | Cả hai đáp án đúng |
|---|---:|---:|---:|---:|
| SigRoute fit trên gốc | 50,00 | 0 | 67,97 | 42,97 |
| Mahalanobis toàn câu fit trên gốc | 50,00 | 0 | 67,97 | 42,97 |
| Residual hạng 32 fit trên gốc | 50,00 | 0 | 67,97 | 42,97 |
| SigRoute fit theo cặp | 50,39 | 1,17 | 66,21 | 40,62 |
| N-gram vùng chỉ dẫn fit theo cặp | 75,00 | 50,00 | 69,14 | 46,09 |
| Mahalanobis vùng chỉ dẫn fit theo cặp | 73,44 | 46,88 | 68,95 | 45,70 |
| Attention vùng chỉ dẫn fit theo cặp | 51,76 | 3,52 | 65,43 | 39,84 |
| Ép đúng nhánh dự kiến | 100 | 100 | 70,51 | 50,00 |
| Chọn hậu nghiệm nếu có nhánh đúng | — | — | 76,95 | 58,98 |

- Trên 128 câu nguyên gốc, SigRoute đạt 127/128 ID, Mahalanobis 128/128. Trên 512 lượt mới SigRoute chọn BoolQ toàn bộ. Vì nguồn nội dung luôn là BoolQ, đây là kết quả nhất quán với nhận diện nguồn. Không thể gọi nó là 512 lỗi. Mục tiêu đã chuyển sang yêu cầu do người viết thiết kế.
- Ở 256 lượt ứng với candidate No, SigRoute được 50% EM, đúng cả hai đáp án ở 0/128 cặp. Ép đúng nhánh được 56,64% và 27/128 cặp. Nếu mỗi lần biết trước nhánh nào trả lời đúng, tối đa chỉ giải được cả hai ở 37/128 cặp. Phần còn lại bị giới hạn bởi hai dự đoán sẵn có.
- Trong 512 lượt, 73 lượt chỉ expert được gán đúng, 33 lượt chỉ expert còn lại đúng, 118 lượt cả hai sai, 288 lượt cả hai đúng. Sửa 32 lỗi và mất 19 câu khi chuyển từ SigRoute sang nhánh được gán, lãi ròng 13. Lấy mẫu lại 64 thân theo khối, 20.000 lần, chênh EM +2,54 điểm, khoảng 95% [+0,20, +4,88]. Khoảng có điều kiện trên hai khung và một cặp checkpoint.
- [Kiểm tra thêm sau khi xem điểm](cross.csv) cấp từ điển “question” và “candidate answer”, lấy mọi lần xuất hiện từng cụm trong chỉ dẫn. Hướng vai trò học từ MNLI và hướng học từ 16 cặp thuộc tính phụ đều chọn đúng 512/512. Nhưng quy tắc đọc cụm sau động từ “Check” hoặc “Judge” cũng đúng 512/512. Không thể coi đó là bằng chứng ưu việt của phương pháp. Trường hợp này chính là lý do cần đối chứng bằng quy tắc bề mặt mạnh.
- Nhiệm vụ được dựng còn có lời giải chuyên biệt bằng cách trả lời câu hỏi rồi so candidate Yes/No. Phép thử chỉ có giá trị chẩn đoán cho hệ bị giới hạn chọn đúng một trong hai expert với đầu ra nguyên trạng. Không coi đây là bằng chứng bắt buộc phải định tuyến trong sản phẩm.
- Các LoRA lịch sử được học nhiều hơn 128 mẫu. Dev và test của dữ liệu cục bộ từng được phát hiện trùng nhau, có log chọn checkpoint theo dev, thiếu thông tin để xác nhận dev trên máy chạy cũ. Các con số là thăm dò. Có cảnh báo thư viện ROUGE dự phòng khi nạp mã chấm điểm, ở đây chỉ chấm so khớp True/False đã chuẩn hóa.

## 6. Tái lập

Từ thư mục dự án, dùng `python3 output/request_routing/validate.py` với NumPy để tự tính lại các bảng chính từ quyết định, nhãn và dự đoán. Chạy `bash output/request_routing/run.sh` để tính lại từ mô hình trên máy hiện tại. Script ghi lại các bảng trong thư mục này và dùng cache ngoài repository. Cần [môi trường có sẵn](../ag128/requirements.txt), mô hình T5-Large trong AGWORK, ba bundle [MNLI](../o4_sequential/models/), hai LoRA lịch sử ở SIG_ARCHIVE theo [cấu hình](../gap_audit/design.py) và dữ liệu trong dự án. Mã dùng MLX ở phần MNLI nên cần Apple Silicon. Không cần huấn luyện lại backbone hay LoRA. Các bảng nguồn thời điểm khảo sát được giữ trong thư mục. Các bước chấm nhóm đều chạy offline và có thể sử dụng đầu ra của nhiều expert để tính chặn trên, không cấp nhãn hoặc kết quả này cho router.

# Dùng hình học đầu vào để làm gì trong continual learning?

## Kết luận

Giữ một phương án định tuyến đơn giản từ đầu vào làm đối chứng. Cần đánh giá chuyển giao bằng lợi ích đối với một **thao tác học cụ thể** ở một ngân sách cụ thể. Một nguồn có thể gây hại khi dùng trực tiếp và vẫn có giá trị nếu học lại cách kết nối. Kết quả dưới đây kiểm tra giới hạn thông tin của cách dùng input distribution. Chưa đo thời gian chạy T5 và chưa so chất lượng với SigRoute trên benchmark gốc.

## Kiểm tra đường chạy trong repo

- [Trích đặc trưng](../../src/sigroute/embeddings/extract_t5.py#L59) dùng encoder T5 đóng băng. [Script T5](../../scripts/run_t5_sepia_cl.sh#L222) có thể bỏ qua bước này nếu đã có cache. [Trainer](../../src/sigroute/trainer/seq2seq.py#L357) đọc cache của task hiện tại để fit signature rồi bỏ ma trận khỏi bộ nhớ.
- [Geometry loss](../../src/sigroute/trainer/seq2seq.py#L551) gọi lại encoder đóng băng theo batch trước khi chạy student. [Directed reclaim](../../src/sigroute/trainer/seq2seq.py#L617) chạy thêm teacher không gradient cho cả batch nếu có ít nhất một teacher hợp lệ. Đây là các điều kiện của cấu hình tương ứng. Không thể quy số lần gọi thành một hệ số latency cố định. [Inference T5](../../entrypoints/run_t5_sepia.py#L379) cũng cần chọn route trước khi lấy kết quả expert. Cache sinh câu của bộ đánh giá khác với chi phí online.
- [SGWI cũ của nhánh causal](../../src/sigroute/trainer/causal_sgwi.py#L691) lấy trung bình embedding task mới, chuyển posterior thành trọng số, gộp các cập nhật BA rồi khởi tạo A qua SVD và B qua bình phương tối thiểu. Chú thích dòng 725–727 và 780–785 ghi lại bản cũ từng đảo ưu tiên theo posterior và có thể bỏ qua bước khởi tạo A khi rank khác 8. Bản hiện tại đã sửa hai đoạn này. [Entrypoint](../../entrypoints/run_sepia_llama_cl.py#L1140) còn có điều kiện gắn encoder và đọc cache. Không có log của lần thử được nhắc tới nên chưa thể quy nguyên nhân. Để kiểm tra log, tìm anchor weights, số module A/B fused và skipped, norm cập nhật trước bước tối ưu đầu tiên.

## Thử nghiệm có kiểm soát

Chạy từ thư mục sepia bằng Python 3, NumPy, SciPy và scikit-learn.

```sh
python3 -W error output/transfer_signal/check.py
```

[check.py](check.py) chỉ đọc train.json của Amazon, Yelp, IMDb và SST2. Bỏ nhãn neutral và gộp đánh giá thành hai cực. Dùng HashingVectorizer 16.384 chiều với ridge tuyến tính, không dùng template riêng. Mỗi miền có 1.200 mẫu nguồn, 100 mẫu để thích nghi khi làm đích và 600 mẫu audit. Chạy 12 cặp có hướng trên 5 seed. Các lượt có dùng lại dữ liệu.

**Phép kiểm tra thay đổi nhãn.** Mỗi nguồn có hai mô hình với cùng văn bản, thứ tự và đặc trưng. Đổi tất cả nhãn y thành −y cho nghiệm ridge −w. Đây là một phản ví dụ có chủ đích. Bất kỳ thống kê chỉ phụ thuộc vào các đầu vào nguồn đều giữ nguyên nếu dùng cùng tham số, seed và quy trình trích đặc trưng. Không cung cấp thêm chỉ dẫn cho biết quy ước nhãn. Khi prompt có mã hóa quy ước, phân phối đầu vào có thể thay đổi.

| Quy ước nguồn | Dùng thẳng | Ridge quanh trọng số nguồn | Học lại một hệ số có dấu |
|---|---:|---:|---:|
| Bình thường | 69,02 | 70,73 | 69,02 |
| Đảo nhãn | 30,98 | 45,09 | 69,02 |

Accuracy %, trung bình 60 lượt mỗi hàng. Học đích từ 0 bằng ridge đạt 63,20%. Ridge quanh trọng số nguồn có penalty giữ gần nguồn trong cả quá trình, không tương đương warm init bằng SGD. Khi học lại một hệ số, hai mô hình cho kết quả bằng nhau do chúng sinh cùng một không gian một chiều. Script kiểm tra trực tiếp điều này. Đây là một hệ quả đại số được minh họa bằng dữ liệu thật, không phải phát hiện rằng LoRA có mức tăng tương tự.

**Kiểm tra chọn nguồn khi không đảo nhãn.** Mỗi lượt chọn giữa ba nguồn khác miền. Tất cả cách chấm dùng cùng 100 mẫu đích, chỉ hai cách gradient sử dụng nhãn. Có 20 lượt chọn. Cột sau là accuracy trung bình khi học lại một hệ số từ nguồn đã chọn.

| Cách chọn | Accuracy |
|---|---:|
| Trung bình đều ba nguồn | 69,02 |
| Cosine giữa hai trung bình đặc trưng | 72,02 |
| Mức giảm loss bậc nhất khi cộng một phần nhỏ cập nhật nguồn | 71,93 |
| Mức đồng thuận giữa hai gradient sau khi chiếu vào hướng nguồn | 71,90 |
| Chọn nguồn tốt nhất bằng chính nhãn audit, chỉ để đo dư địa | 72,53 |

Kết quả không ủng hộ tuyên bố gradient tốt hơn cosine trên bốn miền sentiment này. Đối chứng cosine đơn giản đã rất gần trần chọn một nguồn cho mỗi lượt. Trần này không áp dụng cho phối hợp nhiều nguồn, router chọn theo từng câu hoặc cập nhật mô hình khác. [Kết quả từng cặp](pairs.csv) và [kết quả chọn nguồn](selection.csv).

## Giả thuyết tiếp theo cho LoRA

Giữ nguyên router lúc so sánh. Đầu tiên đo lợi ích giữ nguyên mỗi donor, warm init, học lại ma trận giữa hai cơ sở của donor và LoRA mới, ở cùng lượng dữ liệu và tính cả chi phí chọn. Tập audit phải tách riêng. Nếu chọn donor tốt nhất cũng không hơn các đối chứng đơn giản đáng kể thì dừng phát triển bộ chọn.

Nếu có dư địa, thử đo từ hai microbatch của cùng bước gradient accumulation tại cùng trọng số. Với cập nhật U C Vᵀ của một lớp, U và V trực chuẩn và cố định, gradient theo C bằng Uᵀ G V, G là gradient theo trọng số hiệu dụng của lớp. Có thể tính từ activation h và gradient đầu ra g qua tích ngoài của Uᵀg và Vᵀh rồi cộng theo token. Không lấy nhầm gradient của A hay B hiện tại. Đo tích vô hướng giữa hai gradient theo C của hai microbatch, cộng qua các lớp. Đây là dự đoán bậc nhất cho một bước SGD nhỏ trên C của batch đầu giảm loss batch sau ở cùng mốc. Không cần forward riêng cho từng nguồn, nhưng tính và đọc các cơ sở vẫn tăng theo số nguồn. Điểm này không phải dự báo đáng tin cậy cho warm init toàn phần, tối ưu Adam nhiều bước hay accuracy cuối.

Bài toán chọn nguồn có nhãn trong training khác với chọn expert khi inference. Có thể thử lấy hidden state từ một prefix chung, cố định, không LoRA, cập nhật prototype trong lượt train sẵn có và định tuyến trước layer đầu tiên có LoRA. Khi đó phải đo cái giá của việc không thích nghi prefix và bảo đảm cách trích nhất quán giữa train và inference. Nếu muốn giữ toàn bộ vị trí LoRA hiện tại thì dùng đặc trưng sẵn có trước layer đầu tiên hoặc một router nhẹ riêng.

Tiền lệ gần có [TRGP](https://arxiv.org/abs/2202.02931) và [TreeLoRA](https://proceedings.mlr.press/v267/qian25b.html). Bản thân gradient projection và gradient similarity đã được nghiên cứu. Câu hỏi đáng thử là liệu giá trị của **cùng một adapter** thay đổi có hệ thống theo thao tác chuyển giao, và có thể dùng tín hiệu trong quá trình học để quyết định thao tác đó với chi phí đủ thấp hay không.

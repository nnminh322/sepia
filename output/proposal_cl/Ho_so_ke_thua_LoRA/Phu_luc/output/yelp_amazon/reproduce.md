# Tái lập thí nghiệm Yelp → Amazon

## Kiểm tra kết quả đã lưu

Từ thư mục sepia, dùng Python chuẩn, không cần tải model. Giữ các thư mục cùng vị trí tương đối để kiểm tra các tệp tham chiếu ở `output/ag128`.

```bash
python3 output/yelp_amazon/summarize.py
python3 output/yelp_amazon/dashboard.py
```

Lệnh đầu tính lại các bảng từ dự đoán và xác minh SHA-256 của 40 checkpoint student. Nó cũng đối chiếu chỉ số mẫu, nhãn, mask, số dòng KD, hệ số sau khi giảm theo batch, thứ tự batch, 32 bước huấn luyện và ghép cặp giữa các seed. `dashboard.py` tạo trang HTML có thể mở offline. Các lệnh này ghi lại CSV tổng hợp và HTML. Bảng batches.csv dùng thêm chiều dài chuỗi token trong cache và có thể được dựng lại bằng batch_audit.py với AGWORK đã đặt.

## Huấn luyện từ đầu

Dùng Mac Apple Silicon có Metal, Python 3.11, uv và các phiên bản trong [requirements.txt](../ag128/requirements.txt). Giữ lại source repo, data/CL_Benchmark/Long_Sequence, cấu hình T5 O4, output/ag128, output/gap_audit và output/resubmit/inputs.csv. Biến SIG_ARCHIVE mặc định trỏ đến ~/Desktop/sepia, cần có cache embeddings_t5/t5-large/Long_Sequence và hai tệp LoRA của Yelp trong logs_and_outputs/sigroute_t5l_long_order4_gainlora_s7/outputs/9-yelp/saved_weights. Không sử dụng trọng số expert Amazon đã học.

[run.sh](run.sh) mặc định dùng cache ~/Library/Caches/sepia-ag128. Để chạy mới mà vẫn giữ toàn bộ kết quả cũ, đặt mã vào một thư mục cùng cấp và dùng cache riêng. Ví dụ khi chưa có thư mục đích, thực hiện từ thư mục sepia.

```bash
new_run="$(mktemp -d "$PWD/output/yelp-run.XXXXXXXX")"
cp output/yelp_amazon/*.py output/yelp_amazon/run.sh output/yelp_amazon/viewer.template "$new_run/"
AGWORK="$(mktemp -d)" bash "$new_run/run.sh"
```

Backbone T5-Large công khai ở revision 150ebc2c4b72291e770f58e6057481c8d2ed331a, xác minh checksum khi nạp. Các dữ liệu còn lại xử lý cục bộ. Nếu đã có đủ file, script tiếp tục những nhánh chưa hoàn tất sau khi kiểm tra thiết kế và trọng số. Không trộn file của hai phiên bản code khi thay protocol.

## Cách tính và các tệp

- [protocol.md](protocol.md) ghi thiết kế và giả định. [prepare.py](prepare.py) tính điểm rank 0 trong router SigRoute của repo, xác minh gate với DirectedReclaimController, lấy mặt nạ lồng nhau, tính hệ số và khóa 40 cấu hình trong [design.json](design.json). [scores_train.csv](scores_train.csv) có từng điểm đầu vào, [coverage.csv](coverage.csv) có số lượng theo nhãn và mức trùng với SigRoute. Cột effective_n là bình phương tổng hệ số chia cho tổng bình phương, phản ánh trọng số bị tập trung đến mức nào.
- [experiment.py](experiment.py) dùng lại T5 MLX, supervised loss, optimizer và bộ sinh câu từ A–G. LoRA rank 8, alpha 32 ở 144 ma trận q/v, LoRA+ AdamW fp32 với learning rate 0,0003 và 0,0024, clip norm 1, T5 bfloat16, dropout 0,1, teacher eval và logits cache float16. Dùng 128 câu học ở mọi cấu hình. Tập chấm đầu có cùng 192 mẫu như [lần trước](../ag128/protocol.md). Số mẫu nhận KD được tính trên 128 câu, không loại bất kỳ câu nào khỏi CE.
- [confirm.py](confirm.py) khóa tập chấm mới bằng seed 314159 từ train.json. Loại 320 câu của A–G, các câu train của pilot hỗ trợ nhãn, các input trùng test Amazon và train Yelp sau chuẩn hóa hoa thường cùng khoảng trắng. Đối chiếu input sau tokenization với 320 mẫu cũ. [confirm_rows.json](confirm_rows.json) giữ chỉ số và mã băm. Tập mới chấm 0%, 100% và hai nhánh 50% theo kế hoạch ban đầu. Mức 25% và 75% được bổ sung trước khi xem điểm trên tập mới. Không dùng tập này để học. [teacher_check.json](teacher_check.json) ghi đối chiếu logits với forward Yelp thật.
- [weights](weights/) lưu checkpoint .npz có mảng A, B xếp theo [tên module](weights/modules.json). Không ghi đè adapter gốc. [logs](logs/) chứa lịch sử từng bước. [predictions](predictions/) và [confirm](confirm/) lưu dự đoán của cùng checkpoint kèm hash, index theo train.json. Kết quả chính dùng EM greedy sau chuẩn hóa, tối đa 12 token. NLL là trung bình log loss theo token, tính riêng từng câu, gồm cả EOS. Cột forced dùng tổng log xác suất mỗi chuỗi nhãn hợp lệ gồm EOS. Tập nhãn lấy từ 128 câu học.
- [runs.csv](runs.csv) là từng lượt chấm, [summary.csv](summary.csv) tổng hợp mỗi cấu hình, [contrasts.csv](contrasts.csv) là các hiệu ghép cặp, [by_label.csv](by_label.csv) tách theo nhãn. `fixed` và `broken` đếm số lượt đúng thêm và mất khi so nhánh đầu với nhánh sau trên từng cặp seed × input. Không coi 960 lượt chấm trên 192 câu là mẫu độc lập. Khoảng t là trung bình hiệu ± 2,77645 × SD mẫu của hiệu / √5. Đây là thống kê thăm dò trên 5 seed, không điều chỉnh nhiều so sánh.

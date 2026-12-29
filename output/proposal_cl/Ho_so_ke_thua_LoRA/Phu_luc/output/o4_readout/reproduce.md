# Tái lập bốn mức thích nghi

Mở [compare.html](compare.html) bằng trình duyệt, không cần mạng. Mỗi ô là EM theo %, các hiệu tính bằng điểm phần trăm. Có thể đổi checkpoint nguồn, kiểu đầu ra hoặc seed. Chọn task để xem ba seed và đối chiếu với cùng cách học trên backbone. Bảng luôn giữ một nguồn từ mức 1 đến mức 3.

## Kiểm tra kết quả đã có

Từ thư mục sepia, dùng Python 3.11 với NumPy 2.4.6, SciPy 1.17.1 và scikit-learn 1.8.0. Cần giữ các thư mục output/o4_direct, output/ag128 và output/yelp_amazon kèm trọng số. Các lệnh sau không chạy T5. Các bảng tổng hợp và HTML được ghi lại.

```bash
export PY="$HOME/Library/Caches/sepia-ag128/venv/bin/python"
"$PY" output/o4_readout/evaluate_heads.py
"$PY" output/o4_readout/checks.py
"$PY" output/o4_readout/dashboard.py
(cd output/o4_readout && node check_ui.js)
```

- [shared.py](shared.py) kiểm tra nguồn, dự đoán và dữ liệu bằng [trình xác minh O4](../o4_direct/verify.py). Danh sách nguồn và hash khóa trong [design.json](design.json). Các file đầu vào cũ chỉ được đọc. Trật tự đặc trưng là 128 dòng train trước, sau đó test, theo [thiết kế gốc](../o4_direct/design.json). Index của hai split được đánh riêng.
- [evaluate_heads.py](evaluate_heads.py) đối chiếu lại hash, index, folds, lớp dự đoán, log xác suất đáp án của các mẫu test và toàn bộ điểm tính lại từ đặc trưng. [checks.py](checks.py) kiểm tra gradient trong tọa độ gốc, tính EM lại từ nhãn dự đoán lưu từng câu, so với CSV từng seed và từng mức. [check_ui.js](check_ui.js) kiểm tra 672 tổ hợp trong Node.
- Để huấn luyện lại đầu ra trên đặc trưng đã có, sao chép vào thư mục bên cạnh, giữ các phụ thuộc tương đối, không sao chép heads. Script dưới đây tạo model mới và kết quả riêng.

```bash
new_run="$(mktemp -d "$PWD/output/readout-repeat.XXXXXXXX")"
cp output/o4_readout/*.py output/o4_readout/{design.json,protocol.md,viewer.template,run.sh,check_ui.js} "$new_run/"
cp -R output/o4_readout/features "$new_run/"
bash "$new_run/run.sh" --cached
```

## Trích lại từ checkpoint

Để trích lại toàn bộ từ đầu, làm tương tự nhưng bỏ bước sao chép features và chạy `bash "$new_run/run.sh"`. Cần Apple Silicon, MLX, Metal, uv, các file nguồn và cache như [hướng dẫn O4](../o4_direct/reproduce.md), gồm checkpoint hai seed O4 trong SIG_ARCHIVE, mặc định ~/Desktop/sepia. Môi trường được khóa trong [requirements.txt](../ag128/requirements.txt). Mặc định AGWORK là ~/Library/Caches/sepia-ag128. Nếu thiếu o4-direct.json, script chạy lại bước khóa dữ liệu cũ để khôi phục cache. T5-Large được kiểm tra SHA-256. Khi đổi code hoặc dữ liệu, tạo thư mục kết quả mới. Trong cùng phiên bản có thể chạy tiếp nếu bị ngắt.

### Đặc trưng nào được dùng?

[extract.py](extract.py) nạp các ma trận LoRA gốc từ đúng prefix. Chỉ cấp token đầu vào của câu và tập chuỗi nhãn xác định từ 128 câu học. Encoder và decoder chạy ở eval. Vector h là 1.024 số sau lớp chuẩn hóa cuối decoder ở vị trí xuất phát với token id 0. Không đưa nhãn thật của từng câu vào h. Vector z là tổng log xác suất gồm EOS cho **tất cả** nhãn ứng viên, mỗi nhãn được đưa qua decoder với cùng ngữ cảnh encoder. Nó không chứa chỉ báo đáp án đúng. Không dùng giá trị gold_logp trong CSV để tạo đặc trưng. Trích lại z và kiểm tra sau đó với dự đoán đã có. Để tái lập chính xác kết quả bfloat16, dùng batch 24 với nguồn seed 7 và backbone, batch 16 với nguồn seed 43, theo đúng cấu hình đánh giá trước.

### Đầu ra nào được học?

[train_heads.py](train_heads.py) dùng L-BFGS trên cross-entropy trung bình có phạt L2. Mỗi nhãn có một bias. So sánh ba phương án định trước.

| Tên | Điểm số trước khi chọn nhãn | Số hệ số tối đa được lưu |
|---|---|---:|
| residual, phép chính | z cộng một hiệu chỉnh tuyến tính từ h | 1.025 × K |
| scores | z cộng một hiệu chỉnh tuyến tính từ z | (K + 1) × K |
| linear | Chỉ dùng điểm tuyến tính từ h | 1.025 × K |

K là số nhãn đích. Chọn nhãn có điểm cao nhất. Các đầu học từ h dùng 2.050–14.350 hệ số tùy số nhãn, còn LoRA có 2.359.296 tham số (144 cặp A, B, mỗi ma trận 8 × 1.024). Chỉ đếm phần mở rộng cho task, chưa gồm checkpoint nguồn. Cả residual và scores vẫn phải tính điểm mọi nhãn. linear chỉ cần bước đầu decoder. Đây là so sánh tham số, không đo độ trễ hoặc FLOPs.

Trừ trung bình và chia theo RMS chuẩn vector trên phần train của từng fold, thêm bias sau chuẩn hóa. Khi số chiều lớn hơn số câu, xoay đặc trưng vào không gian sinh bởi các dòng train bằng QR để giảm chi phí giải bài toán tuyến tính. Phép này giữ nghiệm L2 trong không gian gốc. Gộp phép chuẩn hóa vào ma trận cuối trước khi lưu. Gradient được kiểm tra lại trên biểu diễn gốc đã chuẩn hóa. Mức phạt off tương ứng hiệu chỉnh bằng 0. Với linear, nó cho điểm đồng nhất và chọn nhãn đầu nếu hòa. Không chọn theo test.

Mỗi seed chọn độ phạt bằng NLL ngoài fold trên 128 câu, rồi fit lại cả bộ. 32 câu chọn nguồn là một phần của 128 câu này, nên NLL dùng để chọn độ phạt không phải đánh giá độc lập của cả quá trình chọn nguồn. Các chỉ số kết luận đều lấy trên test tách biệt. Ba fold phân tầng vì DBpedia có lớp chỉ có ba câu. Khi các seed chọn cùng độ phạt, nghiệm sau cùng trùng nhau. Folds, chỉ số độ phạt, điểm CV và ma trận được lưu trong [heads](heads/). Mỗi cặp nguồn–đích dùng một tệp, trùng nguồn giữa hai cách chọn được tính một lần.

## Đọc các bảng

| Tệp | Nội dung |
|---|---|
| [macro.csv](macro.csv) | Trung bình đều trên 14 task có nguồn, tỷ lệ thu hẹp, kiểm tra chỉ trên các khoảng cách dương và khoảng bootstrap. |
| [macro_seeds.csv](macro_seeds.csv) | Trung bình 14 task theo từng seed. |
| [by_task.csv](by_task.csv) | Điểm ba seed lấy trung bình theo task, mức tăng thực, số câu sửa đúng và mất đúng cộng trên ba seed, trọng số và khoảng bootstrap. MNLI chỉ xuất hiện ở dòng base. |
| [by_seed.csv](by_seed.csv) | Điểm và chênh lệch theo task, nguồn, seed. |
| [fits.csv](fits.csv) | Độ phạt, NLL từng fold gộp trên 128 câu cho từng cấu hình, số hệ số và sai số tối ưu. cv_0 đến cv_6 lần lượt theo grid trong design.json. |
| [checks.csv](checks.csv) | Hash đặc trưng, hash ma trận, độ lệch log xác suất so với checkpoint gốc. |
| [detail](detail/) | Dự đoán theo câu cho từng nguồn, từng seed, cả phiên bản sinh tự do của LoRA. |
| [features](features/) | Vector decoder h và log xác suất nhãn z theo thứ tự nhãn lưu trong labels. |

old7 dùng nguồn chọn theo EM buộc chọn. old43 đổi sang checkpoint cùng nguồn ở seed 43. greedy7 chọn theo sinh tự do của lượt trước. base dùng T5-Large không gắn adapter. Thứ tự nguồn được chọn trước khi chấm test ở vòng trước. Mức 4 giữ nguyên giữa bốn phép so sánh.

## Bất định và giới hạn

Lấy 20.000 mẫu bootstrap theo cặp với NumPy seed 920117. Lấy lại ba seed có hoàn lại, dùng cùng trọng số seed cho mọi task và mọi mức. Trong từng task lấy lại các câu test có hoàn lại, cùng chỉ số cho mọi mức và mọi seed. Tính trung bình theo task rồi lấy phân vị 2,5% và 97,5%. Khoảng tỷ lệ chỉ tính khi khoảng cách L4 − L2 dương, số lượt như vậy nằm ở positive_replicates. Không thay đổi 14 task, thứ tự O4, tập 128 câu học hay danh tính nguồn trong bootstrap. Khoảng này chỉ mô tả độ nhạy, chưa hiệu chỉnh nhiều so sánh. Không coi các dòng dự đoán lặp theo seed là input độc lập.

## Hai lần rút 96 câu thay thế

[Thiết kế bổ sung](draws.md) được chốt sau khi có kết quả chính. [draw_sets.py](draw_sets.py) khóa mẫu. [draw_train.py](draw_train.py) dùng lại điểm nhãn và đặc trưng test của expert, chỉ tính lại đặc trưng train, fit lại lớp đầu ra và huấn luyện LoRA cho cùng bộ. [draw_report.py](draw_report.py) xác minh ID nguồn, hai split, hệ số, folds, gradient, 32 bước của LoRA và các dự đoán. Dùng lệnh sau từ sepia sau khi có kết quả chính.

```bash
"$PY" output/o4_readout/draw_report.py
```

Để tái lập trên thư mục mới, chạy quy trình trích lại checkpoint trước, sao chép thêm draws.md và draws.sh bên cạnh các file Python đã sao chép ở trên rồi chạy `bash "$new_run/draws.sh"`. Giữ các trọng số trong draws/weights ở máy gốc để kiểm tra trực tiếp. Mỗi lần huấn luyện lưu ma trận đầu ra ở draws/heads và dự đoán ở draws/predictions.

[Theo cặp](draws/per_run.csv) · [Theo task](draws/by_task.csv) · [Tổng hợp](draws/summary.csv) · [Mẫu học](draws/design.json)

Trong bảng bổ sung, fixed_128 giữ nguyên bộ học gốc với ba seed, draw_27 và draw_47 là hai bộ mới mỗi bộ một seed, two_new lấy trung bình riêng hai bộ mới. three_draws dùng seed 7 trên bộ gốc rồi seed 27 và 47 với các bộ tương ứng. Dòng capped_positive_closed là phép kiểm tra bổ sung chỉ xét các task L4 > L2. Trong tử số, phần tăng của từng task được giới hạn ở đúng khoảng cách của task đó để phần vượt LoRA không bù cho phần còn thiếu nơi khác. Không cắt bỏ hiệu âm. Điều kiện L4 > L2 được tính lại theo từng dòng. Không dùng đại lượng này để chọn mô hình hoặc cấu hình.

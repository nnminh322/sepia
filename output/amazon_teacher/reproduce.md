# Cách tái lập

## Xem và kiểm tra tại chỗ

Mở [compare.html](compare.html) trực tiếp để đọc kết quả. Trang hoạt động ngoại tuyến. Dữ liệu hiển thị là kết quả chấm của student sau bước thứ 32. Đơn vị của EM là phần trăm, hiệu EM là điểm phần trăm, NLL là nat/token.

Từ thư mục sepia có thể chạy các lệnh sau với Python 3.11, NumPy 2.4.6 và SciPy 1.17.1. Giữ các thư mục tương đối trong output và các tệp trọng số .npz cục bộ. Các lệnh này không train lại.

```bash
export PY="$HOME/Library/Caches/sepia-ag128/venv/bin/python"
"$PY" output/amazon_teacher/audit.py
"$PY" output/amazon_teacher/summarize.py
"$PY" output/amazon_teacher/posthoc.py
"$PY" output/amazon_teacher/dashboard.py
```

[Kiểm tra](audit.py) xác minh mã băm từng checkpoint, tập mẫu chấm, nhãn, các mặt nạ ngẫu nhiên, tổng hệ số, batch, khởi tạo, bước đầu và số bước huấn luyện. [Tổng hợp](summarize.py) gọi lại bước kiểm tra, sau đó ghi CSV. Khi đang chạy có thể dùng `audit.py --partial` để kiểm tra riêng các nhóm đã xong. Chỉ [dashboard.py](dashboard.py) cần Python thuần.

## Chạy lại từ đầu

Máy gốc chạy trên Apple Silicon với MLX và Metal. [run.sh](run.sh) dùng các phiên bản đã khóa trong [requirements.txt](../ag128/requirements.txt). Cần giữ repo, dữ liệu data/CL_Benchmark/Long_Sequence, cấu hình T5 order 4, output/ag128, output/gap_audit, output/resubmit/inputs.csv và [kết quả thí nghiệm trước](../yelp_amazon/README.md) kèm weights, predictions, confirm và logs. Trọng số .npz bị bỏ qua khi dùng Git nên cần giữ bản cục bộ. SIG_ARCHIVE mặc định là ~/Desktop/sepia, chứa embeddings_t5/t5-large/Long_Sequence và adapter trong logs_and_outputs/sigroute_t5l_long_order4_gainlora_s7/outputs/9-yelp/saved_weights. Backbone T5-Large ở revision 150ebc2c4b72291e770f58e6057481c8d2ed331a, kiểm tra SHA-256 khi nạp. Với cache rỗng, script dùng uv và tải backbone nếu thiếu.

Để không ghi đè các kết quả đã lưu, tạo thư mục mới cùng cấp. Lệnh sau dùng cache sẵn có. Có thể thay AGWORK bằng một thư mục trống để tạo lại cache. Tránh dùng cùng cache cho hai lần train đồng thời.

```bash
new_run="$(mktemp -d "$PWD/output/amazon-repeat.XXXXXXXX")"
cp output/amazon_teacher/*.py output/amazon_teacher/{protocol.md,placebo.md,run.sh,viewer.template} "$new_run/"
AGWORK="$HOME/Library/Caches/sepia-ag128" bash "$new_run/run.sh"
```

- [prepare.py](prepare.py) dùng lại mã prompt của [gap_audit](../gap_audit/design.py), kiểm tra các hash, chia dữ liệu, kiểm tra trùng lặp, fit riêng từng thống kê và khóa các hệ số trong [design.json](design.json). Không ghi văn bản review thô vào thư mục kết quả.
- [experiment_pair.py](experiment_pair.py) nạp adapter từ cache, đối chiếu từng phần tử với tệp A và B gốc của Yelp, dùng chính [vòng train](../yelp_amazon/experiment.py) và [loss](../ag128/train.py) đã dùng trước đó. Cache logits float16 trên cả 128 câu để phục vụ các seed. Chỉ 64 câu theo mặt nạ có hệ số dương. T5-Large bfloat16, LoRA rank 8 alpha 32 trên 144 ma trận q/v, dropout 0,1. AdamW không weight decay, learning rate A 0,0003 và B 0,0024, chuẩn gradient tối đa 1. Nguồn ngẫu nhiên của dropout đặt lại cùng seed từng bước. Không dùng LoRA Amazon cũ.
- [Bộ chấm](../ag128/evaluate.py) sinh greedy độc lập tối đa 12 token. NLL lấy trung bình âm log xác suất token trong nhãn đúng gồm EOS rồi trung bình theo câu. Forced EM so sánh tổng log xác suất mỗi chuỗi nhãn hợp lệ gồm EOS, không chuẩn hóa độ dài. Hai chỉ số phụ dùng teacher forcing. Các hàng của mỗi split được sắp theo index để ghép cặp.
- [Trọng số](weights/) và [dự đoán](predictions/) lưu 50 student mới. [Log](logs/) ghi CE, KD, chuẩn gradient và chỉ số batch ở từng bước. [Teacher](teachers/) lưu hash logits trên các bộ train và dự đoán trực tiếp trên tập chấm mới. 10 student của D0 dùng lại toàn bộ từ [lần trước](../yelp_amazon/weights/). Trong D0, yelp tương ứng rnd50, none là none. Có thể chạy lại cùng thư mục khi bị gián đoạn với cùng code và dữ liệu. Không trộn các phiên bản khác giao thức.

## Cách đọc tệp kết quả

| Tệp | Nội dung |
|---|---|
| [runs.csv](runs.csv) | Điểm student theo bộ × seed × nhánh. new là phép thử chính. pooled gộp original và confirm của D0. Không cộng pooled thêm lần nữa. |
| [summary.csv](summary.csv) | Trung bình và SD mô tả giữa từng tổ hợp bộ × seed, kết quả bỏ seed 7. |
| [contrasts.csv](contrasts.csv) | Hiệu ghép cặp theo từng chỉ số, khoảng t, bỏ seed 7, biên khi bỏ từng bộ, khoảng bootstrap. |
| [pairs.csv](pairs.csv) | Hiệu từng cặp. Với EM, increases và decreases là số câu chuyển từ sai sang đúng và từ đúng sang sai khi đổi từ nhánh phải sang nhánh trái. Với NLL, giảm là tốt hơn. |
| [blocks.csv](blocks.csv) | Tổng hợp riêng theo bộ hoặc theo seed. |
| [training.csv](training.csv) | Mã checkpoint, số câu nhận KD, tổng hệ số, loss và clip gradient cho 60 student kể cả 10 student dùng lại. |
| [distributions.csv](distributions.csv) | Chẩn đoán bổ sung sau khi xem D1. Số lần dự đoán từng nhãn và tỷ lệ nhãn xuất hiện nhiều nhất. Không dùng để loại lượt chạy. |
| [by_label.csv](by_label.csv) | Chỉ số theo nhãn gold. n ở đây là số lượt dự đoán, có lặp lại cùng input. |
| [teacher_scores.csv](teacher_scores.csv) | Điểm của hai teacher chấm trực tiếp trên 384 câu mới, không cập nhật trọng số. |

## Bất định

Với mỗi cặp, tính hiệu trên cùng câu trước. Lấy trung bình 384 câu của từng cặp, sau đó trung bình ba seed trong từng bộ. Khoảng t theo 5 bộ dùng 4 bậc tự do. Khoảng này giữ cố định ba seed và tập chấm. Bootstrap bổ sung 20.000 lần với NumPy seed 896417 lấy mẫu có hoàn lại 5 bộ, 3 seed và 384 câu theo từng trục độc lập, dùng chung chỉ số lấy lại cho mọi nhánh, lấy phân vị 2,5% và 97,5%. Chỉ có ba seed, nên xem đây là kiểm tra độ nhạy. Cả hai cách giữ cố định một checkpoint teacher. D0 chỉ có khoảng t theo 5 seed, không suy ra độ bất định do thay bộ học. Không hiệu chỉnh đa so sánh. Phép so sánh chính duy nhất được chốt trong [protocol.md](protocol.md).

## Phép thử bổ sung

Sau khi thấy backbone không sinh được nhãn hợp lệ, bổ sung [đối chứng hoán vị](placebo.md). [shuffle_train.py](shuffle_train.py) chạy 15 student với cùng mặt nạ và logits Yelp đã đối chiếu bằng SHA-256. [posthoc.py](posthoc.py) kiểm tra 960 ánh xạ trong [thiết kế](shuffle/design.json) trên các vị trí được chọn và tính lại [hiệu ghép cặp](shuffle/contrasts.csv), [điểm từng lượt](shuffle/runs.csv), [kết quả theo bộ và seed](shuffle/blocks.csv), [thay đổi từng cặp](shuffle/pairs.csv), [phân bố nhóm nhãn](label_groups.csv). Nhóm very gộp very negative và very positive. Nhóm other gồm ba nhãn còn lại. Chia nhóm sau khi xem số liệu, chỉ dùng để chẩn đoán. Các checkpoint, log và dự đoán mới của đối chứng nằm trong shuffle. Kết quả chính vẫn dùng đúng ba nhánh ban đầu.

# Dữ liệu và tái lập

## Mở kết quả

[Bảng tương tác](compare.html) hoạt động ngoại tuyến. Hàng là task mới, cột là nguồn cũ. Chọn từng ô để xem điểm nguồn, tập nhãn, ba seed student và tỷ lệ sinh ngoài tập nhãn. Chọn phép đo EM buộc chọn để kiểm tra ảnh hưởng của định dạng. Nguồn được chọn lại bằng điểm buộc chọn trên cùng 32 câu trong phân tích phụ.

| Tệp | Nội dung |
|---|---|
| [summary.csv](summary.csv) | Mỗi task có một dòng greedy và một dòng forced. Các cột new7, new27, new47 là điểm từng student. chosen là nguồn chọn từ train. oracle_sources liệt kê tất cả nguồn đồng hạng cao nhất trên test. greedy_choice_score dùng đúng nguồn được chọn theo greedy kể cả ở dòng forced. |
| [matrix.csv](matrix.csv) | 105 cặp đủ điều kiện, điểm chọn nguồn, điểm test, hiệu so với student, quan hệ nhãn, số seed thắng và số lần sửa đúng hoặc làm sai thêm. Các cột forced_ dùng điểm buộc chọn. |
| [scores.csv](scores.csv) | 165 lượt đánh giá gồm 105 expert cũ, 45 student, 15 backbone. NLL tính theo token gold, có EOS, trung bình theo câu. invalid và unfinished là tỷ lệ phần trăm. |
| [groups.csv](groups.csv) | Trung bình đều theo target trong từng nhóm. same, partial, disjoint xét nguồn có mức trùng nhãn nhiều nhất trong prefix. no_exact gộp partial và disjoint. semantic_pairs gồm CB, Amazon, SST-2. |
| [paired.csv](paired.csv) | Kết quả ghép cặp từng câu. student_correct là số student đúng trên ba seed. paired_delta tính theo đơn vị xác suất. |
| [design.json](design.json) | Thứ tự O4, seed, index theo từng split, nhãn, hash prompt, hash token, hash nguồn, trọng số dùng lại và thống kê Geometry. 128 dòng đầu của mỗi task là train. Phần còn lại là test. |
| [selection](selection/) | Dự đoán trên 32 câu train của từng nguồn. JSON khóa lựa chọn greedy trước khi chạy test mỗi task. |
| [predictions](predictions/) | Dự đoán và điểm theo từng câu test với mã checkpoint. Với adapter nguồn, sha256 là hash của bảng hash hai tệp A, B theo đường dẫn tương đối. |
| [logs](logs/) và [weights](weights/) | 40 student huấn luyện mới. Năm student còn lại được tham chiếu trong design.json, mục reuse. |

## Xác minh và tổng hợp

Từ thư mục sepia, sử dụng Python 3.11 và NumPy. Kiểm tra kết quả không cần chạy model. Giữ trọng số student tại các đường dẫn gốc. Trọng số .npz là file cục bộ bị Git bỏ qua.

```bash
export PY="$HOME/Library/Caches/sepia-ag128/venv/bin/python"
"$PY" output/o4_direct/verify.py
"$PY" output/o4_direct/summarize.py
"$PY" output/o4_direct/sensitivity_table.py
"$PY" output/o4_direct/dashboard.py
(cd output/o4_direct && node check_ui.js)
```

[verify.py](verify.py) kiểm tra từng nguồn có đứng trước đích, số lượng, index, nhãn, hash checkpoint student, tách nhóm, tách token, lịch 32 bước và loss KD bằng 0. Nó tính lại kết quả chọn nguồn chỉ từ các dòng calibration. [summarize.py](summarize.py) gọi lại kiểm tra rồi tính điểm từ dự đoán thô. Các lệnh đều hỗ trợ `--partial` để xem các task đã hoàn tất mà không sửa kết quả đang ghi. [dashboard.py](dashboard.py) đóng gói trang HTML. [check_ui.js](check_ui.js) kiểm tra các lựa chọn trên dữ liệu thật trong Node.

Điểm EM tính bằng phần trăm, chênh lệch bằng điểm phần trăm. Trên từng câu, lấy đúng/sai của nguồn trừ tỷ lệ đúng của ba student. Tính trung bình và khoảng bootstrap bằng 20.000 lần lấy mẫu lại câu có hoàn lại với seed 407000 + vị trí từ 0. Các khoảng giữ cố định task, tập học, nguồn, student và kết quả chọn, không bao gồm bất định khi thay các yếu tố này hoặc điều chỉnh nhiều so sánh. Không gộp các lần chấm cùng câu thành quan sát độc lập. Lấy trung bình 14 task khi báo toàn chuỗi, bỏ MNLI vì chưa có nguồn. correct_extra và correct_lost trong matrix.csv đếm theo lượt câu × seed.

## Tái lập toàn bộ

Cần Apple Silicon với Metal, Python 3.11, uv và [các phiên bản đã khóa](../ag128/requirements.txt). Giữ mã nguồn trong repo, data/CL_Benchmark/Long_Sequence, cấu hình O4, output/ag128, output/gap_audit, output/resubmit/inputs.csv và output/yelp_amazon kèm trọng số khi chạy lại. Biến SIG_ARCHIVE mặc định là ~/Desktop/sepia. Dùng embeddings_t5/t5-large/Long_Sequence và logs_and_outputs/sigroute_t5l_long_order4_gainlora_s7/outputs trong thư mục này. T5-Large công khai được kiểm tra SHA-256 ở revision 150ebc2c4b72291e770f58e6057481c8d2ed331a. Nếu chưa có cache script sẽ lấy bản đã khóa.

Chạy từ sepia trong một thư mục kết quả mới cùng cấp để giữ nguyên bản gốc.

```bash
new_run="$(mktemp -d "$PWD/output/o4-repeat.XXXXXXXX")"
cp output/o4_direct/*.py output/o4_direct/{protocol.md,sensitivity.md,run.sh,viewer.template,check_ui.js} "$new_run/"
AGWORK="$HOME/Library/Caches/sepia-ag128" bash "$new_run/run.sh"
```

[run.sh](run.sh) chuẩn bị cache rồi gọi [lock.py](lock.py) để kiểm tra dữ liệu và chia tập. Mã dùng lại [prompt ban đầu](../gap_audit/design.py) của từng task, chuẩn hóa EM bằng [metrics_text.py](../../src/sigroute/evaluation/metrics_text.py). Tên nhãn khác nhau không được quy đổi thủ công. Dùng tối đa 512 token đầu vào. Các câu bị cắt vẫn được giữ, cờ truncated lưu trong từng dòng. dev và test giống nhau trong bộ dữ liệu này. Thử nghiệm không dùng dev để chọn mô hình và không tạo ra một tập test chưa từng được sử dụng trong nghiên cứu trước.

[sweep.py](sweep.py) kiểm tra SHA-256 của hai ma trận gốc cho từng nguồn và danh sách 144 projection q/v, sau đó gắn trực tiếp vào [T5-Large MLX](../ag128/t5mlx.py). Dùng [vòng train không KD](../yelp_amazon/experiment.py), [optimizer và loss](../ag128/train.py) và [bộ chấm](../ag128/evaluate.py). LoRA rank 8, alpha 32, dropout 0,1, AdamW fp32 cho A và B với learning rate lần lượt 0,0003 và 0,0024, clip chuẩn 1, backbone bfloat16. Từng seed thay đổi khởi tạo, dropout và thứ tự batch. Tập train của student không thay đổi theo seed. Student chỉ học từ 128 câu của task hiện tại, dùng thống kê của các task trước trong loss Geometry. Dùng lại seed 7 nhánh B của RTE, MultiRC, Amazon và seed 27, 47 nhánh none của Amazon. Không nạp LoRA đã học toàn bộ task đích để dự đoán chính nó.

Chấm batch 16 trên 32 câu calibration và batch 24 trên tập test, gom theo độ dài. T5 được chạy ở chế độ eval. Chấm greedy và log xác suất từng chuỗi nhãn dùng chung encoder, sinh greedy không nhận danh sách nhãn hoặc chuỗi đáp án. Điểm forced so tổng log xác suất từng chuỗi có EOS, không chia độ dài. Phép phụ có thể thiên về chuỗi ngắn. Chọn bằng điểm cao nhất trên 32 câu học, hòa thì dùng NLL thấp hơn rồi thứ tự O4. Mốc đa số dùng nhãn phổ biến nhất trên 128 mẫu, hòa lấy nhãn xuất hiện trước. Không chọn checkpoint bằng điểm test.

## Độ nhạy bổ sung

[Xem phạm vi kiểm tra](sensitivity.md). Để chạy cả phần này, cần thêm thư mục logs_and_outputs/sigroute_t5l_long_order4_gainlora_s43/outputs trong SIG_ARCHIVE và [15 student Amazon không KD](../amazon_teacher/weights/) kèm log, design.json, weights/modules.json của thí nghiệm trước. Phần bổ sung trong run.sh gọi [replicate.py](replicate.py) và [sensitivity_table.py](sensitivity_table.py). Chúng chấm lại ở seed 43 các nguồn đã chọn trên 32 câu train của lượt seed 7 cho cả hai phép đo mà không chọn lại theo test, sau đó chấm các student Amazon cũ trên cùng 192 câu test. [So sánh seed nguồn](source_seeds.csv) · [Độ nhạy theo bộ Amazon](amazon_draws.csv) · [Dự đoán bổ sung](sensitivity/).

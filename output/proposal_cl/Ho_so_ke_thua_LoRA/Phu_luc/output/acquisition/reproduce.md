# Tái lập phép đo

Dùng môi trường MLX và cache cục bộ theo [O4](../o4_sequential/reproduce.md). Từ thư mục sepia, chạy lần lượt các lệnh sau. Lệnh cuối chỉ cần Python chuẩn và những bảng đã lưu.

```sh
export AGWORK="$HOME/Library/Caches/sepia-ag128"
export PY="$AGWORK/venv/bin/python"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cd output/acquisition
"$PY" extract_small.py
"$PY" extract_small.py --imdb
"$PY" extract_small.py --own-yelp
"$PY" study.py
"$PY" summary.py
"$PY" fork.py
"$PY" own.py
"$PY" decoder.py
python3 audit.py
```

Cần có các đặc trưng và head cũ trong o4_readout, các bảng và cache của cl_axis cùng các checkpoint student của o4_direct. [extract_small.py](extract_small.py) kiểm tra hash dữ liệu và danh sách module. [study.py](study.py) đối chiếu hash LoRA đã lưu, thứ tự hàng, các fold cũ và NLL hai vị trí gốc. Mỗi vị trí có 1.024 chiều. E là trung bình token không đệm ở tầng cuối encoder. D là trạng thái cuối decoder tại bước sinh đầu tiên. Hai vị trí gốc có thể lấy từ cùng một lần chạy, mỗi nguồn có LoRA cần một lần chạy riêng.

**Bảng chính.** [results.csv](results.csv) ghi từng quyết định theo task, seed, loại head và số mẫu. S là nguồn 128 mẫu cùng seed. Với softmax dùng [bộ fit cũ](../o4_readout/train_heads.py), chọn L2 và vị trí bằng NLL trên ba fold của 128 mẫu. Với ridge dùng ma trận Gram của đặc trưng trừ tâm và chia độ dài RMS, hệ số chặn tự do, 11 mức phạt từ 0,001 đến 100 trên thang log. Dùng công thức leave-one-out cho bình phương sai số dự đoán one-hot ở thang đặc trưng cố định theo tập support, cả khi chọn vị trí. Dùng 32, 64, 128 mẫu đầu cùng tập, có đủ nhãn. Không coi ba ngân sách là ba lần lấy mẫu. Mỗi nhánh chọn đúng một vị trí cho toàn bộ task.

[by_task.csv](by_task.csv) và [macro.csv](macro.csv) trung bình đều qua seed rồi qua task. Base chọn giữa D và E. Source_only chọn giữa S_D và S_E. Both chọn một trong bốn. Oracle dùng đáp án đánh giá để chọn vị trí trên mỗi task và seed sau khi đã fit head. Đây chỉ là chặn trên cho đúng các ứng viên đó. L7, L43 dùng decoder của checkpoint lịch sử lớn, old7 và old43 cho phép chọn thêm hai vị trí gốc cùng một decoder lớn tương ứng. Các cột này là phụ. Fresh là điểm chọn nhãn của LoRA đích đã lưu. [matched.csv](matched.csv) đối chiếu hai chính sách đều có đúng ba vị trí ứng viên, hai vị trí gốc và một decoder lịch sử. Số lần forward khi tìm danh tính nguồn ban đầu vẫn khác.

**Khoảng bất định.** [summary.py](summary.py) tính lại điểm từ [correct.npz](correct.npz), mỗi mảng có ba hàng tương ứng base, source_only và both. Bootstrap ghép cặp 10.000 lượt lấy lại ba seed chung trên các task, đồng thời lấy lại mẫu chấm trong từng task dùng chung giữa seed. Khoảng 95% cho hiệu both trừ base có điều kiện trên danh sách nhiệm vụ, thứ tự, dữ liệu học, danh tính nguồn, các head và quyết định đã fit. Chưa tính biến động khi đổi tập support hoặc các kiểm định hậu nghiệm. Với ridge, dự đoán backbone không đổi theo seed. Không diễn giải ba seed là ba bộ dữ liệu độc lập.

**Đối chứng hậu nghiệm.** [fork.csv](fork.csv) giữ backbone B, cho phép IMDb I hoặc Yelp S hoặc cả hai, với cùng cách fit và chọn bằng NLL. Mỗi tổ hợp dùng các lựa chọn của nó để đo giá trị biên khi mở quyền truy cập. Chưa cân bằng số ứng viên khi thêm một nguồn. [own.csv](own.csv) đọc lại chính LoRA Yelp bằng head cùng loại. Các nhãn holdout của CV head đã tham gia học LoRA này. Chỉ EM trên tập đánh giá độc lập đo chất lượng cuối của toàn đường. Cả hai phép thử được bổ sung sau khi xem một phần kết quả, không dùng để chọn cấu hình chính.

[decoder.csv](decoder.csv) cố định decoder ở cả hai phía, fit lại và kiểm tra EM theo từng seed với các bảng trên. Khoảng bootstrap ghép cặp có cùng điều kiện như phần chính. Đây là kiểm tra hậu nghiệm sau khi thấy lựa chọn encoder hoặc decoder có thể làm đổi dấu chênh lệch trên Yelp.

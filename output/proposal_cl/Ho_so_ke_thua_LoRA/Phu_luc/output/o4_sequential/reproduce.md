# Tái lập thí nghiệm một LoRA

## Xem và kiểm tra nhanh

[Bảng tương tác](compare.html) chạy ngoại tuyến. Chọn seed, loại đầu ra và mốc đối chiếu. Thanh trượt phía dưới chọn bước trong O4, có tính MNLI. Kiểm tra điểm từ chuỗi nhãn đã lưu bằng thư viện chuẩn Python, không cần checkpoint hoặc MLX. Từ thư mục sepia, chạy

```bash
python3 output/o4_sequential/validate.py
(cd output/o4_sequential && node check_ui.js)
```

Phép kiểm tra thứ nhất đọc [predictions.csv](predictions.csv), tính lại EM theo task và seed, rồi so với bảng trung bình, các hiệu, ma trận từng bước. Phép thứ hai kiểm tra điều khiển của bảng tương tác ở 960 trạng thái.

## Chạy lại

Dùng Apple Silicon, Metal, Python 3.11, [các phiên bản của vòng A–G](../ag128/requirements.txt). Các biến môi trường mặc định ở [run.sh](run.sh). Thư mục AGWORK mặc định là ~/Library/Caches/sepia-ag128, chứa venv, t5/model.safetensors, t5/tokenizer.json và o4-direct.json. Cách tạo lại dữ liệu và checkpoint có ở [O4 trực tiếp](../o4_direct/reproduce.md) và [bốn mức](../o4_readout/reproduce.md). Lệnh dưới đây chạy từ sepia. Chọn một chế độ phù hợp.

```bash
# Tính lại thống kê, kiểm tra và tạo HTML từ kết quả đã lưu.
bash output/o4_sequential/run.sh report

# Chạy chuỗi và kiểm tra cuối chuỗi, bỏ qua toàn bộ đối chứng lịch sử.
bash output/o4_sequential/run.sh learn

# Tính lại đối chứng MNLI lịch sử rồi tổng hợp.
bash output/o4_sequential/run.sh reference
```

Không truyền đối số để chạy lần lượt cả hai pha. Khi chạy lại trong cùng thư mục, chương trình kiểm tra cấu hình và dùng lại những head đã khớp với thiết kế. Để fit mới toàn bộ head và giữ kết quả cũ, dùng thư mục khác. Không sao chép design.json vì một phần đường dẫn mã trong chữ ký phụ thuộc vào tên thư mục mới.

```bash
new_run="$(mktemp -d "$PWD/output/o4-repeat.XXXXXXXX")"
cp output/o4_sequential/*.py output/o4_sequential/{protocol.md,sensitivity.md,run.sh,viewer.template,check_ui.js} "$new_run/"
bash "$new_run/run.sh"
```

- [stream.py](stream.py) dùng hàm trích đặc trưng và fit từ o4_readout, mô hình T5 từ ag128. Ba checkpoint duy nhất được dùng trong chuỗi là tệp 7-mnli.npz, 27-mnli.npz và 47-mnli.npz trong [weights](../o4_direct/weights/), mỗi seed dùng một tệp. Nhật ký tương ứng phải có 32 bước CE và KD bằng 0. File chứa dữ liệu đầu vào đã khóa của tất cả task. Khi học từng head, hàm fit chỉ nhận phần train của task hiện tại. Các trường hình học của những task sau MNLI bị loại bỏ. Lệnh learn vẫn cần các module, cấu hình O4 và thống kê nhận dạng dữ liệu đã lưu ở các thư mục trước.
- [recheck.py](recheck.py) khởi tạo lại T5 và nạp các bundle cuối. Tính lại toàn bộ từ token test. So khớp chữ ký của cả đặc trưng và từng dự đoán, kể cả các đầu đối chứng. Không dùng đặc trưng của lần chấm đầu làm đầu vào. Mỗi nhiệm vụ có 56–192 câu test, MultiRC dùng một câu mỗi đoạn. File dev và test trong bộ dữ liệu gốc trùng nhau. Chọn độ phạt bằng cross-validation trên 128 mẫu train.
- [historical.py](historical.py) chỉ chạy sau khi đã đóng gói ba mô hình chính. Pha này cần checkpoint 1-mnli của SigRoute gốc ở SIG_ARCHIVE, mặc định ~/Desktop/sepia. Tận dụng các đặc trưng MNLI đã có cho 5 task và tính lại 9 task còn lại. Xác minh điểm nhãn với kết quả gốc theo từng dòng. Đây là đối chứng riêng, nguồn đã được huấn luyện theo lịch dài hơn trên bộ MNLI gồm 3.000 mẫu.
- [analyse.py](analyse.py) dùng lại đặc trưng, ma trận head, dự đoán tham chiếu và checkpoint LoRA 128 của các vòng trước để kiểm tra các mốc sau khi chuỗi đã hoàn tất. Ghép theo task, seed, chỉ số, mã nhóm và nhãn thật. Kho cũ chọn một nguồn trong số mọi task đi trước theo EM buộc chọn trên 32 mẫu đầu, phá hòa bằng NLL rồi theo thứ tự O4. Đây là 32 trong 128 câu dùng để fit. Kết quả của kho cũ và backbone dùng checkpoint nguồn cố định, ba seed chia fold. Đối với thử nghiệm chính, seed cũng thay đổi checkpoint MNLI. Lấy mẫu bootstrap bằng NumPy seed 20261223.

## Dùng mô hình

Mỗi [bundle](models/) chính gồm hai ma trận xếp chồng A, B của LoRA MNLI, các chuỗi nhãn và token, 14 ma trận có cả bias và thông tin nhận diện. Chương trình [inference.py](inference.py) dùng bundle cùng T5-Large, không cần checkpoint của kho cũ. Khi truyền --linear, chương trình đọc các ma trận thay thế từ tệp có đuôi -linear.npz. Từ bước 2 phiên bản này chỉ cần trạng thái đầu tiên của decoder và bỏ qua vòng chấm từng chuỗi nhãn. MNLI luôn dùng chấm nhãn. Hai bộ ma trận là các phương án triển khai riêng. Không cộng điểm hoặc kết hợp dự đoán giữa chúng.

Đầu vào cần có task ID và prompt đầy đủ theo định dạng của benchmark. Thay đoạn văn bản ví dụ bằng prompt thực tế. Lệnh sau dùng dấu xuống dòng theo cú pháp Bash hoặc Zsh.

```bash
export AGWORK="$HOME/Library/Caches/sepia-ag128"
"$AGWORK/venv/bin/python" output/o4_sequential/inference.py --seed 7 --linear amazon $'Given a review text from an e-commerce platform, please analyze the sentiment polarity expressed in the text. Choose one from the following sentiment categories: very negative, negative, neutral, positive and very positive.\nTitle: Great book\nText: The book was excellent.\nOutput: '
```

LoRA gồm 144 cặp ma trận hạng 8, hệ số nhân 4, trọng số float32. T5 tính trên bfloat16. Trạng thái bước đầu của decoder có 1.024 chiều. Mỗi nhãn của head chính và head tuyến tính độc lập cần 1.025 hệ số float64, đã gộp phép chuẩn hóa và bias. Đối chứng chỉ dùng điểm nhãn cần K + 1 hệ số cho mỗi nhãn. Số tham số báo cáo đếm các hệ số của một phương án, kể cả ma trận 0 khi cross-validation chọn tắt cập nhật. Kích thước tệp nén và số byte theo dtype có thể khác tỷ lệ số tham số.

## Đọc kết quả

| Tệp | Nội dung |
|---|---|
| [protocol.md](protocol.md), [design.json](design.json) | Cấu hình, mã băm dữ liệu, mã học và ba checkpoint MNLI |
| [sensitivity.md](sensitivity.md) | Lý do và giới hạn đối chứng dùng MNLI của kho cũ |
| [by_task.csv](by_task.csv), [by_seed.csv](by_seed.csv), [macro.csv](macro.csv) | Điểm phần trăm theo đích, seed và phạm vi tổng hợp |
| [contrasts.csv](contrasts.csv) | Hiệu giữa hai cột EM, khoảng 95% và số task thắng, hòa, thua theo trung bình ba seed |
| [exploratory.csv](exploratory.csv) | Hai nhóm được xem thêm sau khi có điểm ban đầu, phân loại nhị phân và từ ba nhãn trở lên |
| [matrix.csv](matrix.csv) | 360 ô thực đo, số đúng và số mẫu tại mỗi bước của mỗi seed |
| [stages.csv](stages.csv), [retention.csv](retention.csv) | EM trung bình các task đã thấy, số tham số, BWT, độ quên và điểm trung bình theo thời gian |
| [fits.csv](fits.csv) | Số hệ số, độ phạt chọn trong 128 câu, NLL ngoài fold và sai số gradient cho 126 lần fit |
| [reload.csv](reload.csv), [reload.json](reload.json) | Đối chiếu hai lần chấm trên từng cặp task và seed |
| [seed7](seed7/), [seed27](seed27/), [seed47](seed47/) | Trạng thái sau từng bước, ma trận head, lựa chọn CV, chỉ số nhãn trước và sau |

Các cột residual, linear, scores và fixed dùng nguồn MNLI 128 mẫu. Trong các cột có tiền tố base, history và pool, nguồn lần lượt là backbone trần, MNLI lịch sử và nguồn do kho lịch sử chọn. Tên không có hậu tố là phép chính. Cột lora dùng LoRA mới 128 mẫu của từng đích, chấm nhãn có ràng buộc. Ở hàng MNLI, mọi phương án đều khởi đầu bằng cùng checkpoint 128 mẫu của seed tương ứng để có thể so mốc toàn chuỗi. Điểm 14 task sau là cách so trực tiếp với vòng trước. Các điểm cả 15 task của đối chứng ghép mốc MNLI chung với 14 điểm tham chiếu, không phải chạy lại lịch sử của các phương án đó.

Mỗi bước sau bước đầu, điểm của task cũ được tính lại từ trạng thái decoder và điểm log xác suất nhãn cố định. Dữ liệu này nằm riêng trong bộ đánh giá. Kiểm tra cuối dùng lại token và mô hình đã lưu. BWT là trung bình điểm cuối trừ điểm ngay khi học xong trên 14 task trước Yahoo. Độ quên là trung bình điểm tốt nhất trước bước cuối trừ điểm cuối trên chính các task này. Điểm trung bình theo thời gian là trung bình 15 giá trị macro tích lũy, vì vậy ưu tiên các task đến sớm.

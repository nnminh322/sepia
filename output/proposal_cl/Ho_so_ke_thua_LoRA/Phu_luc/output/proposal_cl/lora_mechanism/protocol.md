# Từ checkpoint đến bằng chứng chuyển giao

## Phạm vi

Dùng [dữ liệu và checkpoint O4](../../o4_direct/reproduce.md) và [thiết kế của thí nghiệm trước](../../o4_direct/design.json). Bộ phân tích hình học dùng 45 LoRA độc lập, mỗi task học 128 mẫu, seed 7, 27, 47. Thí nghiệm chuyển giao tập trung vào SST-2, task 11. Yelp và MNLI đều đi trước SST-2. Chọn Yelp có cùng họ cảm xúc và nhãn khác, chọn MNLI làm đối chứng khác họ. Các lựa chọn có biết kết quả thăm dò cũ. Mỗi nguồn cũng học đúng 128 câu. Không dùng checkpoint SigRoute ngân sách lớn làm nguồn trong pilot mới.

Đây là thăm dò trên một đích đã được xem trước, không phải xác nhận phương pháp trên toàn O4. Các đối chứng B, so sánh ở bước 8, can thiệp nhóm Q và MNLI nguyên nhánh được thêm trong quá trình đọc kết quả. Chưa khóa giả thuyết để kiểm định trên các đích mới. Không dùng điểm test để chọn nhánh phục vụ. Mẫu train và 192 câu test cố định giữa các seed. Điều kiện kiểm tra cũ của O4 vẫn áp dụng, bao gồm giới hạn về dữ liệu và prompt.

## 1. Hình học

Trong [spaces.py](spaces.py), xét từng cặp theo tổ hợp 45 chọn 2. Với hai không gian hạng 8, lấy tổng bình phương cosine của 8 góc chính chia 8. Thang 0 đến 1, hai không gian ngẫu nhiên độc lập đẳng hướng trong 1.024 chiều có kỳ vọng 8/1.024. Tính trên từng module trước khi lấy trung bình, mọi module cùng trọng số. Các hàng cặp không độc lập.

- row là không gian hàng A, col là không gian cột B. Cả hai có đủ hạng trong các checkpoint được kiểm tra.
- change là không gian hàng của A sau học trừ A lúc khởi tạo. Tái tạo A ban đầu theo seed và mã T5 của O4, kiểm tra hash khởi tạo ở các log có trường init. Đại lượng này đòi hỏi giữ hệ tọa độ của quá trình học, không xác định được chỉ từ tích BA.
- cos là cosine Frobenius có dấu giữa hai ma trận hiệu dụng BA. Tính qua các tích nhỏ hạng 8. Không so sánh trực tiếp từng hàng A hay từng cột B.

[Toàn bộ cặp](geometry.csv) · [Theo khối và loại cặp](spaces.csv)

## 2. Khởi tạo và học đích

T5-Large đóng băng, mỗi adapter có 144 phép chiếu q/v, bao gồm 48 ở encoder, 48 ở decoder self-attention và 48 ở cross-attention. Mỗi phép chiếu dùng hạng 8, hệ số 4. Mọi nhánh đều học cả hai thừa số trong 2 epoch, 32 bước với batch 8. Dùng cùng loss B có trọng số và smoothing theo metadata O4, không KD. Tất cả đọc cùng dữ liệu đích, cùng thứ tự batch và seed dropout. Tái dùng student độc lập từ o4_direct. Đây là tác động bổ sung của việc đọc trọng số cũ trên cùng loss có sẵn.

| Arm | Khởi tạo |
|---|---|
| ind | A ngẫu nhiên, B bằng 0 |
| A | Sao chép A Yelp, B bằng 0 |
| randomA | Hoán vị và đổi dấu ngẫu nhiên tọa độ đầu vào của A Yelp riêng mỗi module, bảo toàn phổ kỳ dị, B bằng 0 |
| otherA | A từ MNLI, B bằng 0 |
| B | A bằng 0, B từ Yelp, chuẩn Frobenius mỗi module khớp A ngẫu nhiên gốc |
| randomB | Như B với hoán vị và đổi dấu tọa độ đầu ra |
| otherB | Như B với nguồn MNLI |
| all | Sao chép cả hai thừa số từ Yelp |
| enc / cross / self | Chỉ sao chép cả hai thừa số trong khối chỉ định, phần còn lại khởi tạo độc lập |

Ở B, randomB và otherB, đổi vai trò learning rate để thừa số khác 0 luôn nhận 0,0003 và thừa số ban đầu bằng 0 luôn nhận 0,0024. Đây là đối chứng thay đổi hướng khởi tạo. So sánh chính trong từng họ là B với randomB, A với randomA. Không dùng hiệu B−A để kết luận thừa số nào quan trọng hơn. Các đối chứng hoán vị giữ hạng và phổ nhưng có thể thay đổi độ lớn kích hoạt trên dữ liệu. Trong checkpoint của [reverse.py](reverse.py), khóa A lưu B chuyển vị và khóa B lưu A chuyển vị. Dùng lớp Reverse để nạp.

Tại bước 8 đã thấy 64 mẫu đầu theo thứ tự batch của seed. Các mẫu được xếp theo độ dài trước khi xáo batch. Chạy lại nhánh độc lập và Yelp, kiểm tra CE từng bước với log đầu trong sai số 1e-5. Thêm MNLI nguyên nhánh ở bước 8 và 32. Bước 8 là phép thăm dò tốc độ, không phải thí nghiệm mới lấy độc lập 64 mẫu.

Chấm EM greedy tối đa 12 token. Buộc chọn bằng tổng log xác suất của cả chuỗi nhãn kèm EOS, chỉ dùng để chẩn đoán. [route.py](route.py) dùng một tâm trên mean encoder cuối mỗi task từ 128 mẫu train, covariance chung OAS. Thử đúng 192 input SST-2 ở từng prefix 11–15. Mọi quyết định đều đúng nên tự route cho kết quả y hệt oracle. Không có bằng chứng về quên trên 14 task khác từ phép thử này. Các khoảng ghép cặp lấy trung bình hiệu từng câu qua ba seed trước khi bootstrap 10.000 lần theo câu test. Không bao gồm bất định do lấy lại bộ support hay chọn cặp task. Không hiệu chỉnh nhiều phép so sánh.

[Điểm từng seed](per_seed.csv) · [Khoảng mô tả 95%](paired.csv) · [Router](routes.csv) · [Học sớm](early.csv)

## 3. Định vị bằng can thiệp

[gate.py](gate.py) đặt hệ số riêng trước từng cập nhật q/v của 10 nguồn, tất cả bằng 0 ở mô hình nền. Cùng một đồ thị tính gradient cho 10 nguồn bằng cách ghép các thừa số theo chiều rank. Một lượt cho mỗi đại lượng trên mỗi batch, chi phí phép chiếu vẫn tăng theo số nguồn. Chỉ dùng train SST-2. Điểm là đạo hàm tại 0 khi tăng hệ số của một module, cộng theo các module để được đạo hàm của khối. Đạo hàm có dấu và chưa chuẩn hóa theo độ lớn cập nhật, không phải phần trăm đóng góp.

- margin là nửa chênh lệch giữa trung bình logit Good trừ Bad trên câu Good và trung bình cùng hiệu trên câu Bad. Hai nhóm có trọng số bằng nhau dù số câu là 71 và 57. Hằng số thiên lệch nhãn bị triệt tiêu.
- vocab là trung bình log xác suất của hai token Good và Bad, cân bằng hai nhóm đầu vào. Đây là log trung bình nhân, phản ánh mức sẵn sàng cho cả hai nhãn và phạt thiên lệch mạnh về một nhãn. Nó không đo chính xác xác suất sinh câu hợp lệ.
- Cả hai chỉ xét token đầu. Tại vị trí này decoder self-attention chỉ có một key, nên đổi Q của self-attention không đổi phân phối chú ý. Đã kiểm tra đạo hàm Q này bằng 0. Không suy rộng sang các vị trí sau.

[intervene.py](intervene.py) là kiểm tra hậu nghiệm ở hệ số thực 1, không học đích. Trên 192 câu SST-2, so backbone, toàn bộ LoRA nguồn, chỉ 8 Q đầu encoder và toàn bộ trừ 8 Q đó. WiC được thêm làm đối chứng sau khi thấy đạo hàm lớn. AUC là xác suất một câu Good có logit Good−Bad lớn hơn một câu Bad, hòa tính 0,5. Nó cho biết thứ tự điểm, không yêu cầu đúng ngưỡng hoặc sinh đúng từ. First và valid tương ứng chính xác token đầu và thuộc một trong hai token nhãn. Không so các cột này trực tiếp với EM toàn câu.

[Theo từng module](gates.csv) · [Đạo hàm theo khối](gate_summary.csv) · [Can thiệp](ablation.csv) · [Từng câu](interventions.csv)

## Tái lập

Từ thư mục này trên máy có cache O4, dùng [môi trường MLX đã có](../../o4_direct/reproduce.md). Các script chỉ ghi kết quả tại đây. Giữ nguyên log và checkpoint lịch sử.

```sh
export AGWORK="$HOME/Library/Caches/sepia-ag128"
export PY="$AGWORK/venv/bin/python"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
for file in pilot reverse route spaces gate intervene early early_blocks report learn
do
  "$PY" -u "$file.py" || break
done
```
 
[early_blocks.py](early_blocks.py) cũng tái lập tám bước đầu với từng khối. [learn.py](learn.py) kiểm tra lại EM và ghép dự đoán theo câu cho hai mốc. Ở [token_summary.csv](token_summary.csv), valid_cost là âm log tổng xác suất Good và Bad. decision_cost là âm log xác suất token đúng sau khi chuẩn hóa trên hai token này. Tổng hai thành phần được kiểm tra bằng âm log xác suất token đúng. Báo trung bình theo câu, không cân bằng lớp như đạo hàm. within đếm thắng nghiêm ngặt, tie ghi riêng. Tất cả dùng đúng token đầu, phép đo buộc chọn trong bảng học xét cả EOS.

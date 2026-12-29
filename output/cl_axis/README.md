# Học từ lịch sử hay đọc tốt hơn từ backbone?

[Luận điểm, prior work và tiêu chí quyết định](axis.md) · [Theo task](control_tasks.csv) · [Theo lựa chọn](control_selection.csv) · [Khoảng ước lượng](control.csv) · [Tín hiệu biểu diễn](signals.csv)

**Kết luận thăm dò.** Trước khi thiết kế cách kế thừa, cần đo giá trị mà lịch sử bổ sung được sau khi đã cho phép đọc các biểu diễn có sẵn trong backbone. Trên O4, thay vị trí đọc ở backbone có ảnh hưởng lớn. Lợi ích trung bình khi thêm một nguồn MNLI vào lựa chọn đó còn nhỏ và chưa chắc chắn.

## 1. So sánh

T5-Large. Chỉ xét 14 task sau MNLI, mỗi task một tập 128 mẫu học cố định, tổng 2.351 mẫu đánh giá mỗi seed. Dùng đúng prompt và token của [thí nghiệm tuần tự](../o4_sequential/README.md). Có sẵn task ID và tập nhãn khi đánh giá. MNLI là LoRA đã học từ 128 mẫu, giữ nguyên cho cả chuỗi. Mỗi đặc trưng 1.024 chiều được đọc bằng một head tuyến tính độc lập ở task đích. Chọn một vị trí đọc cho cả task bằng NLL nhỏ nhất qua ba fold trên train, dùng cùng các fold để chọn độ phạt. Fit lại head trên 128 mẫu. Tách với routing từng truy vấn.

| Đặc trưng có thể chọn khi học head đích | EM trung bình, % |
|---|---:|
| Trạng thái đầu tiên ở tầng cuối decoder gốc | 63,67 |
| Trung bình token không đệm tầng cuối encoder gốc | 66,94 |
| Trạng thái decoder với LoRA MNLI | 66,47 |
| Chọn giữa decoder gốc và decoder MNLI | 68,19 |
| **Chọn giữa encoder và decoder gốc** | **71,00** |
| Thêm decoder MNLI vào hai vị trí gốc | 71,44 |
| Mốc riêng, huấn luyện LoRA mới trên target và chọn nhãn theo log xác suất | 70,82 |

- Với hai ứng viên mỗi bên, chọn hai vị trí gốc hơn chọn hai decoder **2,81 điểm** [0,98 đến 4,56]. Hai vị trí gốc dùng được trong cùng một forward. Hai decoder cần tính riêng khi LoRA cũng tác động encoder.
- Với cùng hai vị trí gốc, thêm lựa chọn MNLI thay đổi **+0,44 điểm** [−0,80 đến +1,78]. Seed 7, 27, 47 lần lượt tăng 0,19, 0,88, 0,26. MNLI được chọn 17/42 lượt. Có bốn task tăng, ba giảm, bảy không đổi. Riêng COPA tăng 5,67. Bỏ COPA khi tính lại trung bình thì chênh lệch còn +0,04. Đây là phân tích độ nhạy hậu nghiệm.
- Hai vị trí gốc so với LoRA mới chênh **+0,18 điểm** [−1,81 đến +2,23]. Không đủ căn cứ kết luận tương đương. Backbone đạt 41,84 ở Yahoo so với LoRA riêng 55,21, trong khi AGNews đạt 85,42 so với 73,09. Các phương án khác nhau về cách đọc đầu ra, tối ưu và chi phí.
- Chọn nguồn tốt nhất bằng đáp án test theo từng cặp task và seed chỉ là chặn trên thực nghiệm cho chính các head đã fit. Hai decoder đạt 69,05. Hai vị trí gốc đạt 71,13. Cả ba đạt 72,51. Không phải trần của biểu diễn hay của forward transfer nói chung.

### Vì sao cần xét lại kết luận về MNLI?

| Task | Decoder gốc | Encoder gốc | Decoder MNLI | LoRA mới |
|---|---:|---:|---:|---:|
| Amazon | 27,95 | 46,88 | 48,61 | 45,31 |
| Yelp | 24,83 | 48,44 | 42,53 | 52,95 |
| SST-2 | 72,40 | 88,54 | 89,93 | 90,97 |
| RTE | 80,21 | 64,06 | 83,68 | 82,64 |
| CB | 94,64 | 76,79 | 94,64 | 91,07 |

So hai decoder vẫn cho chênh lệch thật +2,80 điểm. Bỏ bốn task Amazon, Yelp, SST-2 và IMDb thì còn −1,66. Trên Amazon, so riêng hai decoder tạo ấn tượng MNLI giúp tới 20,66 điểm. Một head đọc từ encoder gốc đã khôi phục phần lớn khoảng cách. Điều này chưa cho biết MNLI sử dụng cùng thông tin hay thay đổi cách mã hóa nó. Cũng chưa kiểm tra encoder MNLI hay mọi tầng trung gian.

## 2. Các phép đo trước khi bổ sung đối chứng encoder

[Quy tắc ban đầu](protocol.md) · [Kết quả các quy tắc](policies.csv) · [Theo task](by_task.csv) · [Theo seed](matched.csv) · [Tín hiệu train](support.csv) · [Đối chứng bổ sung](addendum.md)

Giữ đúng hai nguồn là decoder gốc và decoder MNLI. So tín hiệu đo từ 128 mẫu với chênh lệch EM sau fit head trên mẫu đánh giá. Spearman dùng 14 trung bình task. Các số mô tả chưa được kiểm tra trên task mới. Các tín hiệu có dấu chọn MNLI nếu dương ở từng seed. Mọi điểm EM ở bảng dưới dùng head tuyến tính độc lập sau lựa chọn.

| Tín hiệu | Spearman | EM khi chọn theo tín hiệu, % |
|---|---:|---:|
| Độ dời tâm chia độ phân tán ban đầu | 0,02 | — |
| Mức đổi hình học, 1 trừ linear CKA | 0,42 | — |
| Thay đổi alignment đặc trưng với nhãn, U-centered | 0,43 | 67,93 |
| Chênh lệch EM trực tiếp trên 128 mẫu | −0,06 | 64,30 |
| Lợi thế NLL khi chuẩn hóa trong tập nhãn | −0,02 | 64,18 |
| Lợi thế log xác suất chuỗi nhãn đúng gồm EOS, không chuẩn hóa lại trong tập nhãn | 0,77 | 68,82 |
| Lợi thế NLL của head qua ba fold | 0,82 | 68,19 |

Log xác suất nhãn đúng đơn giản đạt điểm chọn cao hơn quy tắc CV ở cặp này. Tương quan hạng và lợi ích của quyết định chọn theo dấu là hai tiêu chí khác nhau. Tín hiệu tốt trên một cặp nguồn có thể mất ý nghĩa khi đổi tập ứng viên. Không có cơ sở khẳng định mọi tín hiệu trực tiếp thất bại hay cần một mạng chọn nguồn. Độ dời tâm trên cùng task qua hai đường tính cũng khác khoảng cách giữa hai dataset của router.

## 3. Phạm vi và tái lập

Các số là trung bình đều theo task và seed. Khoảng 95% dùng 20.000 lượt bootstrap ghép cặp, lấy lại seed chung cho các task và lấy lại mẫu đánh giá trong từng task chung cho các seed. Cố định task, thứ tự, tập train và lựa chọn đã fit. Không phản ánh sai số khi rút tập 128 khác, thử nguồn khác hoặc chọn giả thuyết sau khi xem kết quả. Đối chứng encoder được thêm sau khi thấy điểm hai decoder. Chưa đánh giá quên khi test thiếu ID hay sinh mở. Chưa kiểm soát huấn luyện nguồn với nhãn hoán vị. Không suy rộng sang toàn bộ LoRA, kho expert lịch sử hay KD.

Từ thư mục sepia, kiểm tra lại các lựa chọn và EM bằng thư viện chuẩn Python với các bảng đã lưu.

```sh
python3 output/cl_axis/verify.py
```

Để tái tính từ checkpoint trên máy này dùng [môi trường MLX của O4](../o4_sequential/reproduce.md), dữ liệu cục bộ và cache đã có. Lệnh thứ nhất thu đặc trưng MNLI trên train. Lệnh thứ hai tính encoder gốc và fit các head mới. Hai script tiếp theo đối chiếu kết quả theo mẫu. Script cuối kiểm tra tính bất biến của head.

```sh
export AGWORK="$HOME/Library/Caches/sepia-ag128"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd output/cl_axis
for f in collect.py encoder.py assess.py compare.py invariance.py verify.py
do
  "$AGWORK/venv/bin/python" "$f" || break
done
```

Đặc trưng tính lại và trọng số head encoder nằm trong `$AGWORK/cl_axis`. Không sửa checkpoint gốc. Các kiểm tra khớp mã băm dữ liệu và LoRA, thứ tự mẫu, nhãn và fold. Bộ đối chứng dùng các dự đoán đã lưu của hai decoder và LoRA riêng.

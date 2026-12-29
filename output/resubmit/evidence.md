# Bằng chứng và giới hạn của đề xuất sửa SigRoute

## 1. Các số nào đã có từ vòng trước?

Nguồn là [bản nộp](../../submission/17901_SigRoute_Distributional_.pdf) §3–4, [phụ lục](../../submission/17901_SigRoute_Distributional__Technical%20Supplement.pdf) A.3–A.6, B.3, B.6–B.7 và C.2–C.6, cùng [OpenReview](../../submission/sigroute_openreview_reviews.md). Số dưới đây do tác giả báo, chưa tái lập từ đầy đủ checkpoint, router và prediction seed 42.

| T5-Large, Long O4 | Base | Geometry | Full |
|---|---:|---:|---:|
| L2 một tâm, AP theo Bảng 14 | 76,42 | — | 80,70 |
| SigRoute r=8, AP theo Bảng 15 | 80,23 | 80,78 | 81,47 |
| Cấp task ID, AP theo [rebuttal](../../submission/sigroute_openreview_reviews.md#L484) | 80,38 | 80,89 | 81,56 |
| Khoảng cách AP đến đúng task ID | 0,15 | 0,11 | 0,09 |

- Đổi L2 sang SigRoute cải thiện 3,81 điểm với Base và 0,77 với Full. Đổi Base sang Full được 4,28 với L2 và 1,24 với SigRoute. Hai thay đổi có tương tác 3,04 điểm theo trị tuyệt đối. Cần dựng lại ma trận này với đối chứng mạnh hơn L2.
- Trong 1,24 điểm ở dòng thứ hai, 1,18 vẫn còn khi biết task và 0,06 là phần thu hẹp khoảng cách. Phân rã số học của số đã làm tròn không xác định hiệu quả trên chính nhóm bị route sai. Ngay cả chênh lệch nhỏ toàn cục cũng có thể lớn trên tập con hiếm.
- Trên cùng Full, Bảng 8 cho K=5 r=0 đạt 81,36 AP với 390 lỗi và r=8 đạt 81,47 với 189 lỗi. Trong 429 lần đổi expert, 163 câu từ sai sang đúng, 54 từ đúng sang sai, 212 không đổi trạng thái EM. 212 gồm cả trường hợp cả hai đều sai. Đây là đổi router trên cùng bank, khác với thêm một expert ở phần 3.
- [Rebuttal XnXF](../../submission/sigroute_openreview_reviews.md#L129) báo EPI-style 81,30 AP và 380 lỗi. [Rebuttal 4128](../../submission/sigroute_openreview_reviews.md#L209) báo prompt LLM 81,40 AP. Đây là thông tin do tác giả cung cấp. Không tính khoảng tin cậy mới từ các con số làm tròn. Phải xác nhận code, split, budget và seeds trước khi đưa lại vào bảng chính.
- Bảng 16 ghi SuperNI O1 từ 51,86 lên 52,50, L2 chỉ sai hai task ID trong 1.197 mẫu. B.6 ghi T5 O1 đạt 52,01 ± 0,40 qua ba seed. Trên TRACE, Bảng 4 bài chính cho OP cao hơn Any-SSR nhưng BWT kém hơn. Có lý do để báo scope hẹp.

## 2. Thí nghiệm mới trên embedding T5-Large

**Nguồn.** [Thư mục cache ở bản dự án cũ](/Users/nnminh322/Desktop/sepia/embeddings_t5/t5-large/Long_Sequence) được nhận diện qua đường dẫn hồ sơ rebuttal cũ. 15 file train.npz, mỗi hàng 1.024 chiều FP32. Số dòng khớp với cả 15 file train.json hiện tại. Bản train.json ở hai thư mục khớp từng byte. [Manifest](inputs.csv) ghi mã kiểm tra của cache và dữ liệu. Cache không kèm commit model, prompt từng dòng hay hash tokenizer. Chưa xác nhận là cache chính xác của run seed 42 trong paper. Không dùng thứ tự nhãn lớp trong probe.

**Thiết kế.** [probe.py](probe.py) chạy ba fold. SHA-256 trên bytes từng vector, tám byte đầu modulo ba quyết định fold. Các vector giống hệt luôn ở cùng phía, kể cả giữa các task. MultiRC chỉ có 1.566 vector khác nhau trên 2.000 dòng. Giữ tần suất gốc khi tính điểm. Chưa gộp các câu gần trùng. Mỗi vòng fit trên hai phần, đánh giá phần thứ ba. Mỗi hàng được chấm ngoài phần fit đúng một lần. Dùng thứ tự O4 để phá hòa. Không gọi decoder, không sử dụng dev/test cho phép đo này. Các tập fit chồng lấn nên ba fold không phải ba seed độc lập.

**So sánh.** Chạy trực tiếp [router gốc](../../src/sigroute/router/router.py) với K=5, rank 8, partition seed 42, shrinkage ss_diag, mười lần khởi tạo k-means. Giữ nguyên dữ liệu cho tất cả phương án. L2 năm tâm lấy khoảng cách nhỏ nhất. Gaussian giữ cùng tâm, khối lượng và scale đã shrink. Gaussian r=8 dùng tọa độ chuẩn hóa tuyến tính, fit lại factor tương quan bằng cùng [hàm](../../src/sigroute/copula/factor.py). Tại r=8, đây là Gaussian với covariance gồm phần đường chéo và phần hạng thấp. Không dùng CDF. Mô hình này thuộc họ quen thuộc của [mixtures of factor analyzers](https://www.cs.toronto.edu/~fritz/absps/tr96-1.html), cách ước lượng ở đây dựa trên cụm cố định.

| Router | Lỗi task ID trên 55.650 dòng | Tỷ lệ lỗi trung bình đều theo task |
|---|---:|---:|
| Một tâm L2 | 1.478 | 2,881% |
| Năm tâm L2 | 238 | 0,497% |
| Student-t, K=5, r=0 | 238 | 0,437% |
| Student-t, K=10, r=0 | 203 | 0,448% |
| Gaussian, K=5, r=0 | 231 | 0,434% |
| Gaussian, K=5, r=8 | 216 | 0,959% |
| SigRoute đã nộp, K=5, r=8 | 210 | 0,799% |
| Năm tâm k-means, Mahalanobis chung | 6 | 0,010% |

[Số tổng hợp](comparison.csv) · [Fold 0](fold0.csv) · [Fold 1](fold1.csv) · [Fold 2](fold2.csv). Cột fixed và broken tính khi đổi từ SigRoute đã nộp sang phương án trong hàng. Cột changed còn gồm sai sang sai. Macro là trung bình 15 tỷ lệ lỗi riêng, mỗi task có cùng trọng số như trong AP. Đây vẫn là tỷ lệ lỗi task ID.

**Hai phát hiện.** Thứ nhất, r=8 giảm 28 lỗi gộp so với r=0, trong khi macro error tăng từ 0,437% lên 0,799%. Riêng MultiRC tăng từ 2 lên 114 và CB từ 4 lên 11. Gaussian r=8 sát số lỗi micro của SigRoute nhưng macro tệ hơn. Chưa có lý do mặc định giữ r=8 hoặc thay thế bằng Gaussian r=8. Thứ hai, metric có thể quan trọng hơn số cụm. Đối chứng Mahalanobis cộng ma trận scatter quanh từng tâm, từ toàn bộ phần fit đã thấy. Chấm theo tâm gần nhất sau whitening, dùng một covariance full chung. Không có nhãn lớp và không phải reproduction EPI. Không thể đồng nhất với hàng EPI-style 380 lỗi trên test trong rebuttal.

**Kiểm tra lại.** [metric.py](metric.py) dùng giải hệ tam giác độc lập để whitening. Với một tâm mỗi task, full covariance gộp quanh từng tâm cũng chỉ sai 6 lần, so với 1.089 ở phiên bản diagonal. Với năm tâm, full covariance quanh năm tâm cũng cho 6 lỗi, khớp từng task và từng fold của probe. [Bảng metric](metric.csv). [prefix.py](prefix.py) dùng bộ giải Cholesky, cập nhật scatter chỉ từ prefix và chấm lại sau mỗi lần thêm task. Cả O3/O4 đều có 4/1/1 lỗi cuối theo fold. Tuy vậy, O3 có 4 thay đổi giữa hai expert cũ, O4 có 3. [Dữ liệu prefix](prefix.csv). Đối chứng dùng trạng thái chung thay đổi, khác với bất biến điểm của SigRoute. Chênh lệch này phải được đánh giá, không nên mặc định nó đủ giá trị để bù số lỗi lớn hơn.

**Hàm ý giới hạn.** Mọi phương án đều nhìn feature của prompt hiện tại. Trên văn bản thô, [kiểm tra dòng đầu](../sigroute/check_prompts.py) chạy lại cho 70.861/70.861 Long và 1.197/1.197 SuperNI task ID chính xác. COPA là nhánh mặc định duy nhất khi không có instruction. Đây là quyền quan sát khác với embedding gộp. Chưa chứng minh embedding dựa bao nhiêu vào instruction hay khả năng tiếp tục đúng dưới paraphrase. Phải thử cùng bank trên prompt biến đổi và test độc lập. Chưa có latency end-to-end cho biến thể Gaussian hoặc Mahalanobis trong pilot.

## 3. Đối chiếu dự đoán qua từng giai đoạn

[stages.py](stages.py) đọc bốn [thư mục SigRoute T5](/Users/nnminh322/Desktop/sepia/logs_and_outputs) có tên `sigroute_t5l_long_order{3,4}_gainlora_s{7,43}`. Kiểm tra tbdpen_stats.npz tại 56 stage có prediction, xác nhận copula, K=5, r=8 và đọc partition seed. Đối chiếu chuỗi nhãn đã chuẩn hóa theo thứ tự từng task với test.json hiện tại và tính lại EM, khớp all_results.json ở độ chính xác bốn chữ số thập phân. Dữ liệu không có sample ID bất biến hoặc trường routed expert. Ghép theo task và vị trí dòng, giả định thứ tự ổn định. Cả bốn thư mục đều thiếu file prediction stage 15. Chỉ sử dụng các chuyển tiếp 1→2 đến 13→14. Không sử dụng làm số AP/FT cuối hay bằng chứng causal về gate.

Định nghĩa tập nhãn bởi các chuỗi gold đã chuẩn hóa trong train của mỗi task. Một lần mất là đáp án đúng trước đó và sai ở bước kế tiếp. Một lần sửa có hướng ngược lại. Mỗi input cũ được so ở nhiều bước, các seed dùng lại mẫu. Không xem các lượt so là độc lập.

| Tập nhãn task cũ và task vừa thêm | Lượt so | Đáp án thay đổi | Đúng→sai | Sai→đúng | Mất với đáp án ngoài bộ cũ, trong bộ vừa thêm |
|---|---:|---:|---:|---:|---:|
| Trùng hoàn toàn | 109.988 | 38 | 17 | 13 | 0 |
| Khác nhau | 1.498.836 | 303 | 148 | 0 | 147 |
| Tổng | 1.608.824 | 341 | 165 | 13 | 147 |

Có 147/165 sự kiện mất điểm kèm đầu ra ngoài tập nhãn cũ. Đây là số đếm micro, phụ thuộc benchmark, task và thứ tự. Nó không chứng minh 89% mức FT đến từ format. Một nhãn thuộc bộ mới có thể đồng thời sai về nội dung. MNLI có 131/7.600 nhãn test là dấu gạch ngang, được chuẩn hóa thành chuỗi rỗng theo scorer. Script kiểm tra không có thay đổi đúng/sai nào trên các dòng ấy. Cần xử lý nhất quán với baseline. Không tự xóa mẫu để thay điểm.

**Ví dụ O4 ở bước 9→10.** Khi thêm Amazon, IMDb có 13/7.600 dự đoán đổi mỗi seed. Hai nhóm có bảy dòng chung. Seed 7 mất 9, sửa 0. Seed 43 mất 11, sửa 0. Trên Yelp, seed 7 mất 3, sửa 4. Seed 43 mất 1, sửa 5. Trên IMDb, quy đổi hậu kiểm “positive/very positive” thành Good và “negative/very negative” thành Bad, để neutral không ánh xạ, khôi phục cực tính đúng cho 9/9 và 10/11 câu vừa mất. Không dùng cách quy đổi này lúc inference hoặc thay đổi EM chính thức. Việc chọn cặp và phép quy đổi diễn ra sau khi thấy log. Kiểm tra lại trên cặp khác và giao thức độc lập trước khi nêu như kết luận. [Tất cả chuyển tiếp](stages.csv) · [Các đáp án đổi khi thêm Amazon](amazon.csv), lọc stage=10 để xem O4.

## 4. Kiểm tra trước khi dùng số cũ

1. **FT.** Với điểm cũ bất biến, ưu tiên task cũ khi hòa, cùng thứ tự mẫu và giải mã tất định, một mẫu được chọn đúng task ở cuối cũng đã đúng ở các giai đoạn trước từ khi task xuất hiện. Trên Long, FT không thể vượt trung bình tỷ lệ route sai cuối của 14 task đầu. Theo Bảng 9, 124 lỗi ở các task 7.600 mẫu và 65 ở MultiRC có 4.848 mẫu. O4 loại Yahoo có bốn lỗi, O3 loại WiC có không lỗi. Cận lần lượt 0,20855 và 0,21231 điểm. Bảng 15 ghi O4 Base/Geometry 0,43/0,27 và O3 0,35/0,22. Các giá trị cần giải trình nếu đúng cùng router, prefix và dữ liệu. Đây là cận có điều kiện. Không dùng cận thay số FT. Kiểm tra từng checkpoint, hash cache và ma trận gốc.
2. **Dev/test.** Hai file trùng từng byte ở cả 30 task T5 cục bộ. B.3 mô tả giữ checkpoint tốt nhất. [Entrypoint](../../entrypoints/run_t5_sepia.py#L474) đọc dev và [khôi phục](../../entrypoints/run_t5_sepia.py#L578) bản tốt nhất khi có. Xác nhận bằng manifest riêng của từng bản chạy. Nếu trùng ở run đã công bố, tách dev từ train hoặc ấn định số epoch trước khi chạy lại, không chọn cấu hình trên test. Với đánh giá cuối, dành thêm một tập xác nhận chưa được dùng trong quá trình phát triển.
3. **PFD.** [Bài ICML và phụ lục](https://raw.githubusercontent.com/mlresearch/v267/main/assets/cheng25j/cheng25j.pdf) §4, A.1, B, C.3 và Bảng 6–7, 10, 14. SuperNI dùng accuracy cho ba task phân loại. Thứ tự trong Bảng 7 trùng O1/O2 của repo. Long Order 1/2 trong Bảng 10 tương ứng O4/O3 sau chuẩn hóa tên. B mô tả trung bình hai order ở thí nghiệm chính và order 1 ở các thí nghiệm khác. Bảng 14 T5 chỉ có một số mỗi benchmark. Không mặc định 51,88 là trung bình hoặc một lần chạy matched O1. PFD ghi T5 SuperNI rank 8 và 100 epoch, SigRoute rank 4 và 20 epoch. Đặt số trích dẫn riêng. Tính cả accuracy/EM theo đúng scorer lẫn ROUGE-L trên đầu ra thật từng stage. Rebuttal ghi 0/300 mismatch ở cuối, không chứng minh hai metric tương đương với đầu ra tùy ý.
4. **Method và code.** [Teacher](../../src/sigroute/expert/directed_teacher.py#L264) trong snapshot tính coverage trên mọi cặp component, còn B.7 mô tả graph thưa. B.7 ghi quyết định admissibility không đổi trên bank đã kiểm tra. So lại mask theo seed và stage. [Trainer](../../src/sigroute/trainer/seq2seq.py#L521) có hai nhánh CE khác nhau, trong đó geometry lấy trung bình token từng câu trước khi gộp câu. Kiểm tra reduction và batch size đặc biệt khi output dài ngắn khác nhau. [Launcher](../../scripts/run_t5_sepia_cl.sh#L99) mặc định nối seed router với seed run. Tách hai nguồn biến thiên khi claim fixed routing.

## 5. Tái lập

Từ thư mục sepia, chạy `python3 output/resubmit/check.py` để đối chiếu CSV với nhau, cận FT và các con số trong báo cáo. Lệnh này không cần torch. Để chạy lại các phép đo cần cache và log cũ hoặc bản sao cùng checksum. Trong môi trường Python 3.11 đã dùng torch 2.16.0, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.8.0 và threadpoolctl 3.8.0. Chạy lần lượt các lệnh sau trong môi trường tương ứng. Các lệnh thí nghiệm ghi lại CSV trong thư mục này.

```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
archive="$HOME/Desktop/sepia"
cache="$archive/embeddings_t5/t5-large/Long_Sequence"
python3 output/resubmit/probe.py "$cache"
python3 output/resubmit/prefix.py "$cache"
python3 output/resubmit/metric.py "$cache"
python3 output/resubmit/stages.py "$archive/logs_and_outputs"
python3 output/sigroute/check_prompts.py
python3 output/resubmit/check.py
```

Bảy test thuộc [test_copula_router.py](../../tests/test_copula_router.py) đã qua trong môi trường thử. Chúng kiểm tra cách tính router trong repo. Chúng không xác minh số liệu run đã nộp.

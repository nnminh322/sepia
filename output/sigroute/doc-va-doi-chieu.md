# SigRoute sau quyết định của AAAI-27

**Bài 17901 bị từ chối ngày 01/12/2026.** SPC đánh giá cao bài toán và cách kết hợp định tuyến với huấn luyện expert. Họ vẫn chưa thấy đủ bằng chứng về tính mới, lợi ích so với router đơn giản hơn, khả năng phân biệt các task gần nhau và hiệu quả khi số task tăng. AC đồng ý với SPC.

**Nhận định của mình.** Bằng chứng tốt nhất của bài là phân tích được hai cách cải thiện kết quả cuối cùng khi không biết task ID. Ta có thể chọn đúng expert thường xuyên hơn và có thể huấn luyện từng expert tốt hơn. Bằng chứng cho việc huấn luyện chủ yếu giúp xử lý các lần chọn sai còn yếu. Đối chứng mình chạy thêm cho thấy ngay cả trên Long Sequence, mẫu câu hướng dẫn cố định đã đủ để nhận diện task trong bản dữ liệu đi kèm.

## 1. Từ review đến quyết định

Bản lưu OpenReview có 14 mục, gồm bốn review có điểm, một AI review, năm phản hồi của tác giả, thông báo Phase 1, meta-review, nhận xét AC và quyết định. Tác giả phản hồi ngày 01/11, SPC viết meta-review ngày 10/11 và AC đồng ý ngày 14/11. Bản lưu không cho biết từng reviewer có thay đổi điểm sau rebuttal hay không.

| Reviewer · điểm · độ tự tin | Vấn đề quyết định đánh giá | Phản hồi của tác giả và điều còn bỏ ngỏ |
|---|---|---|
| XnXF · 4 · 4 | PFD có cùng cách chấm và thứ tự task không? Một prototype có đại diện cho EPI không? Huấn luyện giúp gì khi chọn sai expert? | Tác giả báo 0/300 dự đoán khác điểm EM và ROUGE-L, bổ sung EPI-style cùng expert và phân tích oracle. Chưa khớp được thứ tự cho số 51,88 của PFD. EPI-style là bản điều chỉnh. Chưa tách đầy đủ tổn thất theo hướng định tuyến sai. |
| 4128 · 2 · 4 | Vì sao cần mô hình mật độ phức tạp nếu có thể nhận diện ý định? Điều gì xảy ra khi embedding không phân biệt được hai task? Chi phí ở 50–100 task? | Trên O4, tác giả báo SigRoute 81,47 AP ở 200 ms và prompt LLM 81,40 ở 600 ms. Chênh 0,07 AP chỉ mang tính mô tả. Phụ lục A.3 đã lưu sẵn các đại lượng để tránh tính lại định thức lớn cho từng truy vấn. Vẫn thiếu phép đo khi tăng số task. |
| dKAb · 6 · 3 | Ủng hộ bài, đồng thời lưu ý lợi ích nhỏ trên SuperNI và giới hạn của việc chỉ huấn luyện expert mới. | Có thêm phân tích ba seed và các task bị giảm chất lượng định tuyến. Nếu task mới bị chuyển sang expert cũ đã đóng băng, huấn luyện expert mới không trực tiếp sửa được câu trả lời đó. |
| 9Fvu · 4 · 5 | Cần kiểm soát tài nguyên, độ bất định, mức chồng lấn và trường hợp thất bại. | Phụ lục B.6 đã có ba seed T5. Rebuttal báo Full trừ Base trên Long O4 là +1,20 AP, khoảng tin cậy ghép cặp 95% từ 0,80 đến 1,60. Kết quả này chỉ áp dụng cho phép so sánh nội bộ đó. Đã đo thời gian và bộ nhớ của các phương pháp nhưng chưa cân bằng ngân sách. |

AI review không nằm trong bốn điểm của SPC. Các góp ý hữu ích gồm phân rã theo từng bộ expert, nêu rõ cách tính trọng số và chuẩn hóa loss, đối chiếu các phương pháp liên quan như LEMoE và MixLoRA-DSI. Meta-review vẫn đánh giá so sánh với router đa tâm và semantic router là chưa đủ. Không có căn cứ để nói hội đồng đã bỏ qua rebuttal hay một reviewer duy nhất quyết định kết quả.

## 2. Bằng chứng thực nghiệm nói được gì?

Mỗi task có một LoRA riêng và một mô hình phân phối embedding trên backbone đóng băng. Lúc suy luận, SigRoute chọn một expert bằng hỗn hợp Student-t và hiệu chỉnh phụ thuộc qua Gaussian copula hạng thấp. Lúc huấn luyện, phương pháp dùng điểm hạng 0 để tăng trọng số mẫu khó và chọn expert cũ làm teacher. Phụ lục B.7 bổ sung một điều kiện quan trọng cho công thức 11. Teacher phải vượt ngưỡng bao phủ ở cấp task, rồi đóng góp theo mức cạnh tranh đầu vào và xác suất gán cho đáp án đúng. Loss chưng cất lấy trung bình trên những mẫu đủ điều kiện. Trên O4, 35/105 cặp task đủ điều kiện. Tỷ lệ này không cho biết có bao nhiêu mẫu thực sự được chưng cất.

### Hai phép đổi router cho hai kích thước hiệu ứng khác nhau

T5-Large, Long Sequence O4, seed 42. AP là trung bình điểm từng task ở cuối chuỗi. Bảng dưới lấy từ Bảng 14 của phụ lục.

| Router | Expert huấn luyện thông thường | Expert huấn luyện đầy đủ | Lợi ích của huấn luyện |
|---|---:|---:|---:|
| Prototype L2 | 76,42 | 80,70 | +4,28 |
| SigRoute K=5, r=8 | 80,23 | 81,47 | +1,24 |
| Lợi ích của đổi router | **+3,81** | **+0,77** | |

Tổng mức tăng từ 76,42 lên 81,47 là 5,05 điểm. Cải thiện do đổi router phụ thuộc vào bộ expert. Nếu đã có expert tốt, lợi ích biên của router giảm 3,04 điểm. Vì vậy con số +3,81 trong Bảng 5 bài chính cần đi kèm điều kiện huấn luyện Base.

- **Riêng phần copula.** Với cùng bộ expert Full và K=5, số lỗi giảm từ 390 xuống 189 trên 70.861 mẫu, AP tăng từ 81,36 lên 81,47. Có 309 lần sửa đúng và 108 lần làm sai mới. Ở cấp câu trả lời, 163 trường hợp tốt lên và 54 tệ đi. MultiRC tăng từ 4 lên 65 lỗi, IMDb từ 18 lên 27. Số lỗi là tổng theo mẫu, còn AP cho các task trọng số bằng nhau.
- **Đối chứng đơn giản.** K=10, r=0 chỉ còn 205 lỗi. Bảng 10 chưa có AP hay độ trễ cho cấu hình này. Ở K=5, r=0, Gaussian có 388 lỗi, Student-t có 390. Đây là lý do nên so trực tiếp các cấu hình đơn giản về AP và thời gian. Hạng 4 cho 161 lỗi, ít hơn hạng 8 trong phép quét. Không nên chọn lại hạng dựa trên tập test.
- **So với router mạnh hơn.** Rebuttal báo EPI-style có 380 lỗi và 81,30 AP. SigRoute giảm khoảng một nửa số lỗi nhưng chỉ hơn 0,17 AP. Cần tách độ chính xác chọn expert khỏi giá trị thực tế của câu trả lời.

### Phân rã mức tăng do huấn luyện

Theo bảng oracle trong phản hồi AI review, trên O4 ở cùng router, AP khi biết đúng task tăng từ 80,38 lên 81,56. Khoảng cách giữa oracle và AP thực tế giảm từ 0,15 xuống 0,09. Từ các số đã làm tròn,

**+1,24 AP = +1,18 AP khi biết đúng task + 0,06 điểm thu hẹp khoảng cách với oracle.**

Khoảng 95% mức tăng vẫn xuất hiện khi đã biết đúng task. Đây là phân rã số học. Muốn kiểm tra cơ chế trong công thức 1, cần đo chênh lệch giữa expert nhận nhầm và expert đúng trên cùng mẫu, theo hướng cũ sang mới và mới sang cũ. Phép so sánh 163 tốt lên và 54 tệ đi ở trên thay đổi router, nên không thể dùng nó để giải thích riêng tác dụng của chưng cất.

**Các benchmark còn lại.** Trên SuperNI O1, prototype chỉ sai 2/1.197 mẫu. Từ cấu hình tách expert 51,86 đến Full 52,50 chỉ thêm 0,64 AP. So với PFD 51,88, chênh lệch 0,62 dùng seed 42, còn trung bình ba seed của SigRoute là 52,01 ± 0,40. Trên TRACE, SigRoute hơn Any-SSR 4,08 và 3,83 điểm OP ở hai thứ tự nhưng BWT thấp hơn, lần lượt −0,25 và −0,30 so với 0. Các kết quả LLaMA trong bài thiếu độ bất định để đánh giá độ ổn định của thứ hạng.

## 3. Ba điểm cần kiểm tra trước khi dùng lại kết quả

Đây là các kiểm tra riêng khi đọc hồ sơ và mã nguồn. SPC không nêu ba phát hiện cụ thể này làm lý do từ chối.

### A. Dòng đầu prompt xác định được task trên bản dữ liệu T5

Mình dựng chuỗi đầu vào theo đúng hàm tạo prompt trong dự án. Với mỗi task, chương trình chỉ giữ mã băm SHA-256 của dòng hướng dẫn đầu tiên trong tập train và chỉ số expert tương ứng. Khi kiểm tra, hàm chọn expert chỉ nhận chuỗi prompt và bảng tra. Với Long Sequence, COPA là task duy nhất không có hướng dẫn cố định, nên nhận những prompt không khớp mục nào trong bảng.

| Benchmark | Dòng cố định phân biệt được trong train | Số mẫu test chọn đúng task | Cặp dev/test giống từng byte |
|---|---:|---:|---:|
| SuperNI | 15 | 1.197 / 1.197 | 15 / 15 |
| Long Sequence | 14 và một task mặc định | 70.861 / 70.861 | 15 / 15 |

Mình đã đối chiếu chuỗi mà script tạo với hàm tạo prompt gốc trên toàn bộ mẫu train và test. Kết quả đo **task ID trước khi tokenize** ở cuối chuỗi, chưa chạy sinh câu trả lời. Phép thử sử dụng văn bản gốc nên có đầu vào khác một router chỉ được xem embedding đã gộp. Nó cho thấy cấu trúc benchmark cung cấp tín hiệu nhận diện rất mạnh. Chưa thể kết luận SigRoute thực tế dựa bao nhiêu vào tín hiệu đó.

**Thí nghiệm phân biệt được các giả thuyết.** Giữ bộ expert và văn bản đưa vào expert như cũ. Chỉ thay đầu vào cho router bằng ba phiên bản gồm prompt gốc, các cách diễn đạt mới giữ nguyên ý định và phần nội dung đã bỏ khuôn hướng dẫn riêng. Dựng lại chữ ký từ train tương ứng cho từng điều kiện. So cả đối chứng dòng đầu, prototype, đa tâm, K=10 hạng 0 và SigRoute. Nếu thiếu chỉ dẫn khiến nhiệm vụ không xác định, báo riêng nhóm đó.

### B. Tập chọn checkpoint trùng tập đánh giá

Cả 30 cặp tệp dev/test trùng từng byte trong bản dữ liệu cục bộ. Phụ lục B.3 ghi T5 đánh giá sau mỗi 5 epoch và giữ expert tốt nhất. Mã nguồn đọc dev cho bước này, khôi phục expert tốt nhất rồi đánh giá trên test. Nếu các lần chạy trong bài dùng đúng dữ liệu và quy trình đó, việc chọn checkpoint đã dựa trên tập đánh giá cuối. Chưa xác minh được phiên bản dữ liệu của từng lần chạy hoặc độ lớn của sai lệch. Không suy rộng kết quả này sang TRACE.

**Cách khắc phục.** Đối chiếu mã băm dữ liệu, lịch đánh giá và checkpoint của từng lần chạy. Tách dev từ train theo quy tắc cố định hoặc ấn định trước số epoch. Giữ test độc lập và áp dụng cùng quy trình cho các baseline. Nếu phải giữ cách chấm của nghiên cứu trước, báo riêng kết quả theo giao thức đó.

### C. Cận trên của chỉ số quên FT không khớp hai hàng ablation

Theo Mệnh đề 1, khi điểm của các task cũ bất biến và cách xử lý hòa điểm cố định, mẫu được định tuyến đúng ở cuối chuỗi cũng đã đúng từ khi task đó xuất hiện. Với expert đóng băng, cùng mẫu, cùng đáp án tham chiếu và giải mã tất định, điểm exact match của các mẫu ấy không đổi. Mức giảm trên task i không thể vượt tỷ lệ định tuyến sai cuối chuỗi của task i.

FT ở mục 4.1 lấy trung bình trên 14 task đầu. Bảng 7 phụ lục cho biết Yahoo đứng cuối O4. Loại 4 lỗi Yahoo khỏi Bảng 9 còn 120 lỗi trên các task có 7.600 mẫu mỗi task và 65 lỗi MultiRC trên 4.848 mẫu. Do đó

**FT ≤ (100 / 14) × (120 / 7.600 + 65 / 4.848) ≈ 0,209 điểm.**

Bảng 15 ghi Base 0,43 và Geometry 0,27, đều vượt cận. Full 0,05 nằm trong cận. Điều này cần được giải thích nếu ba hàng thật sự dùng cùng router hạng 8 xuyên suốt các giai đoạn. Cần đối chiếu ma trận điểm theo giai đoạn, phiên bản router, thứ tự mẫu, checkpoint và cache dự đoán. Cận trên không phải giá trị FT để thay vào bảng.

## 4. Nên ưu tiên gì nếu phát triển tiếp?

1. **Xác nhận giao thức và tính lại FT** trước khi diễn giải các chênh lệch nhỏ. Lưu theo từng mẫu task thật, task được chọn, đầu ra của hai expert và mã lần chạy.
2. **Thử độ bền khi thay cách diễn đạt hướng dẫn.** Đây là phép thử trực tiếp cho lý do cần router phân phối trong tình huống có thể dùng quy tắc đơn giản.
3. **Đo đồng thời chất lượng và chi phí.** Với cùng expert, báo AP, FT, lỗi theo task, thời gian lấy embedding, thời gian chọn expert, tổng độ trễ và bộ nhớ. Tách riêng thử tải ở 50–100 chữ ký khỏi huấn luyện thực sự trên 50–100 task.

## Nguồn và khả năng tái lập

- [Bài chính](../../submission/17901_SigRoute_Distributional_.pdf), mục 3–4 và Bảng 1–5. [Phụ lục kỹ thuật](../../submission/17901_SigRoute_Distributional__Technical%20Supplement.pdf), A.3–A.6, B.3, B.6–B.7, C.1–C.6 và Bảng 7–16.
- [Bản trích các review, phản hồi và quyết định](../../submission/sigroute_openreview_reviews.md) đã đối chiếu với [bản lưu OpenReview](../../submission/SigRoute_%20Distributional%20Task%20Signatures%20for%20Expert%20Routing%20in%20Continual%20Learning%20of%20Large%20Language%20Models%20_%20OpenReview.html). Số liệu bổ sung trong rebuttal được ghi theo tác giả. Mình chưa tái lập các phép đo đó từ log huấn luyện.
- [Dữ liệu T5](../../data/CL_Benchmark/) và [hàm tạo prompt](../../src/sigroute/data/cl_datasets.py) ở dòng 47–66, 151–158. [Chương trình T5](../../entrypoints/run_t5_sepia.py) ở dòng 470–490, 578 và 686. [Trainer](../../src/sigroute/trainer/seq2seq.py) ở dòng 281–319.
- Chạy lại hai kiểm tra dữ liệu bằng `python3 output/sigroute/check_prompts.py` từ thư mục gốc. [Script](check_prompts.py) chỉ dùng thư viện chuẩn Python, không tải mô hình và không ghi vào dữ liệu.

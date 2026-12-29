# Đánh giá phản biện về identifiability

29 thg 12, 2026 · @Nguyễn Nhật Minh

Phản biện đúng ở điểm chính: trước khi thiết kế extractor, phải hỏi dữ liệu có cho biết đâu là yêu cầu hay không. Tuy vậy H0 chưa được phát biểu chặt, bằng chứng SGD không kiểm tra H0, và novelty hẹp hơn phản biện nghĩ.

## Đánh giá từng điểm

| Điểm của phản biện | Đánh giá | Lý do |
| --- | --- | --- |
| 1. Hai sửa đổi về attention và Mahalanobis | Đúng | Điều kiện trong README cũng đúng: router theo yêu cầu khi a²/u > b²/v. Tôi đã nói hơi quá khi viết Mahalanobis sẽ chọn sai hướng |
| 2. H0 đứng trước H1, H2, H3 | Đúng, chưa chặt | Cần nêu rõ truy vấn triển khai, đích và giả định |
| 3.2. Phải tách ba nguồn dao động | Đúng | Tôi đã trộn cả ba trong bảng 20 lần chạy. Kết quả tách nằm bên dưới |
| 3.3. Baseline đơn giản đe doạ motivation | Đúng, và còn nặng hơn | Chỉ gộp 32 token đầu, không học và không cần biết ranh giới, đã đạt 100% và 95,4% |
| 4. Ghép chéo cần biết ranh giới | Đúng | Đây là thông tin giám sát tôi chưa khai báo. Thiết lập “biết lúc train, không biết lúc test” là thiết lập đáng làm |
| 5. SGD là bằng chứng trực tiếp | Chưa đúng | SGD đo việc thiếu thông tin, không đo H0 |
| 7. Bảng triển vọng novelty | Lạc quan | Hai công trình đã làm phần tổng quát |
| 8. Bảng 2×2 | Đúng, cần bổ sung | Kết quả đảo chiều giữa task đã học và task mới, nên phải chạy cả hai |

## H0 cần được phát biểu chặt hơn

H0 hiện hỏi dữ liệu CL có đủ bằng chứng để biết đặc trưng nào quyết định task hay không. Với bảng sentiment và topic ở mục 2, câu trả lời luôn là không, nên H0 ở dạng này chưa phải một câu hỏi nghiên cứu. Định nghĩa dùng được là:

> Gọi H là tập mọi router khớp hoàn toàn với dữ liệu mà giao thức CL cho phép dùng, trong lớp mô hình đã chọn. Router **xác định được** trên phân phối truy vấn Q nếu mọi router trong H đều chọn expert tốt như nhau trên Q.

Định nghĩa này làm lộ bốn điều mà phản biện chưa nói:

1. **Phụ thuộc Q.** Nếu truy vấn thật giống benchmark, mọi router trong H đều đúng và H0 vô hại. Paper phải chỉ ra Q nào có thật.
2. **Phụ thuộc đích.** “Expert tốt” là expert đúng yêu cầu hay expert trả lời đúng? Hai đích có thể khác nhau. Trên BoolQ và MultiRC, ép về expert đúng yêu cầu chỉ tăng 2,54 điểm EM.
3. **Phụ thuộc giả định, không chỉ dữ liệu.** Quy tắc “đọc 32 token đầu” thu hẹp H mà không cần thêm một mẫu nào. Vì vậy ba tầng H0, representation và routing không tách rời: chọn cách gộp token cũng là thêm một giả định.
4. **Chưa chắc là vấn đề của CL.** Trong bảng sentiment và topic, train chung cả hai task cũng không phân biệt được hai router. Vấn đề chỉ thuộc về CL khi **train chung thì xác định được, còn học tuần tự thì không**.

Điểm 4 là điểm quan trọng nhất cho việc chọn dữ liệu. Dòng task phải có đủ giao nhau để train chung giải được, ví dụ cùng một yêu cầu xuất hiện lại trên nội dung khác ở task sau.

## Kết quả bảng 2×2

Tôi đã chạy thiết kế ở mục 8. Hai nhánh dữ liệu dùng cùng thân câu, cùng số câu và cùng số bước. Số trong bảng là tỷ lệ route đúng yêu cầu trên câu mâu thuẫn (%).

| Thiết lập | A: mean, lặp câu gốc | B: mean, đối chứng | C: attention, lặp câu gốc | D: attention, đối chứng |
| --- | --- | --- | --- | --- |
| Học và chấm trên cùng nhóm task | 30,0 | 99,0 | 83,7 | 100 |
| Task mới, prototype và cosine | 26,8 | 38,0 | 61,6 | 95,8 |
| Task mới, Mahalanobis | 55,5 | 55,3 | 67,2 | 96,1 |

**Câu trả lời phụ thuộc vào việc task đã gặp hay chưa.**

- **Cùng nhóm task:** D − B chỉ là 1 điểm. Đúng như phản biện dự đoán, có thể bỏ attention pooling.
- **Task mới, route bằng cosine:** D − B là 57,7 điểm, khoảng tin cậy 95% từ 54,5 đến 60,5. B − A chỉ là 11,2 điểm.

Cách giải thích hợp lý là hai cách gộp học hai thứ khác nhau. Với mean pooling, cặp đối chứng dạy *hướng nào trong embedding* ứng với các yêu cầu đã gặp. Với attention, nó dạy *nhìn vào đâu*. Chỉ điều thứ hai chuyển được sang yêu cầu chưa gặp. Vì CL luôn có task mới, rút lại attention pooling ở thời điểm này là hơi sớm.

B − A gần bằng 0 với Mahalanobis là điều phải xảy ra, vì một phép chiếu tuyến tính khả nghịch không đổi khoảng cách này. Đưa cặp đối chứng vào cả covariance cũng chỉ thay đổi 0,4 điểm.

### Khi không có đối chứng, dao động chủ yếu đến từ seed

Tôi chạy chéo 10 seed với 4 tập task đầu (3 hoặc 5 task, mỗi cỡ hai tập), attention pooling, route bằng cosine.

| Dữ liệu học | Trung bình | Thấp nhất và cao nhất | Do seed | Do số task | Do danh tính task | Tương tác |
| --- | --- | --- | --- | --- | --- | --- |
| Lặp câu gốc | 54,3 | 6,9 đến 100 | 80% | 2% | 3% | 15% |
| Có đối chứng | 97,9 | 73,9 đến 100 | 17% | 7% | 6% | 70% |

Mọi lần chạy đều khớp dữ liệu train từ 99,2% trở lên. Vậy với cùng dữ liệu và cùng loss, seed (khởi tạo và thứ tự batch) là yếu tố chính quyết định router đọc yêu cầu hay đọc nội dung. Không có đối chứng, 17 trên 40 lần chạy route đúng dưới 50%. Có đối chứng thì không lần nào. Đây là bằng chứng trực tiếp nhất cho H0 trong các phép thử của tôi.

### Hai điểm yếu chưa giải quyết

| Cách gộp | Mâu thuẫn (%) | Chỉ viết lại (%) | Mâu thuẫn và viết lại (%) | Mâu thuẫn, chỉ dẫn ở cuối (%) |
| --- | --- | --- | --- | --- |
| Toàn input, không học | 54,4 | 95,0 | 31,7 | 50,6 |
| 32 token đầu, không học | 100 | 94,4 | 95,4 | 36,9 |
| Vùng chỉ dẫn, biết ranh giới lúc test | 100 | 91,1 | 87,5 | 100 |
| Attention học với đối chứng | 96,1 | 67,5 | 59,5 | 80,8 |

Tất cả dòng đều route bằng Mahalanobis.

- **Khi chỉ dẫn luôn ở đầu, quy tắc 32 token đầu đã đủ.** Attention chỉ có lợi khi vị trí chỉ dẫn thay đổi và lúc test không biết ranh giới.
- **Attention học được lại kém khi câu chỉ dẫn được viết lại.** Nó tụt từ 95,0% xuống 67,5% so với mean pooling. Mỗi task đầu chỉ có một cách viết, nên có thể cần thêm tín hiệu thứ hai: nhiều cách viết cho cùng một yêu cầu.

## SGD chứng minh được gì

Tôi đã đọc check.py, sgd.csv và collisions.csv. Các số trong bảng khớp với tệp, nhưng cách diễn giải cần sửa ba chỗ.

**Ví dụ “Yes, that’s right.” không giải thích mức tăng.** Trên 14 lượt trùng câu, cách được đề xuất lại kém cách gộp toàn input:

| T5, đúng intent (%) | Chỉ lượt hiện tại | Gộp toàn input | Đọc toàn input, gộp tại lượt hiện tại |
| --- | --- | --- | --- |
| 14 lượt trùng câu | 10,0 | 50,0 | 17,1 |
| 1.138 lượt còn lại | 68,6 | 49,4 | 74,7 |

Trong mức tăng 6,13 điểm toàn tập, 14 lượt này chỉ đóng góp 0,09 điểm. README của bạn có ghi con số 17,14%, nhưng bản phản biện bỏ qua nó.

**SGD không kiểm tra H0.** SGD cho thấy lượt hiện tại *thiếu thông tin*. H0 nói về việc dữ liệu train *không phân biệt được hai quy tắc*. Đây là hai vấn đề khác nhau và cần hai phép thử khác nhau.

**SGD không hoàn toàn tự nhiên.** Dialogue được một bộ mô phỏng tạo dàn ý, rồi người được thuê viết lại ([bài gốc](https://ar5iv.arxiv.org/html/1909.05855)). Reviewer có thể bắt lỗi nếu paper gọi đây là hội thoại tự nhiên.

Phản biện đúng về access\_v3. Mức 0,17 đến 0,56 là replay trừ online của cùng một gate. Tôi đã đọc sai chỗ này và đã sửa trong tài liệu trước.

## Novelty hẹp hơn phản biện đánh giá

Phản biện xếp việc phân tích sự nhập nhằng trong CL là có tiềm năng. Ở mức tổng quát, ý này đã có người làm:

| Công trình | Đã có gì | Chưa có gì |
| --- | --- | --- |
| [Continual Feature Selection](https://ar5iv.labs.arxiv.org/html/2203.01012) | Định nghĩa đặc trưng giả cục bộ: đúng trong task hiện tại nhưng sai trên toàn chuỗi. Backbone và head cũ đều đóng băng, nên lỗi không phải do quên | Chỉ làm trên ảnh, không có yêu cầu bằng ngôn ngữ |
| [Where is the Truth?](https://arxiv.org/pdf/2402.06434) | Chỉ ra trường hợp train chung học đúng còn học tuần tự thì không, kể cả khi lưu hết dữ liệu cũ | Chỉ làm trên ảnh, không xét routing, không đề xuất cách sửa |
| [CL in the Presence of Spurious Correlation](https://ar5iv.labs.arxiv.org/html/2303.11863) | Đo thiên lệch truyền giữa các task, có thử PackNet là một dạng cô lập tham số | Cách sửa cần nhãn nhóm và bộ nhớ mẫu |

Phản biện cũng xếp việc bảo vệ truy cập task cũ khi có đối thủ mới là đáng nghiên cứu nhất. access\_v1 của bạn đã đo đúng hiện tượng này. Mức mất thêm 8,96 điểm với T5 và 15,92 với MiniLM chỉ còn −0,63 và 0,47 khi gộp tại lượt hiện tại. Một quy tắc không cần học đã gần như xoá hiện tượng, nên ý này cần dữ liệu khó hơn.

## Câu hỏi nghiên cứu và bước tiếp theo

Câu hỏi ở mục 6 rộng hơn câu cũ, nhưng nó đúng với mọi bài về tương quan giả. Bảng 2×2 gợi ý một câu hẹp hơn và riêng hơn:

> **Trong CL với expert tách riêng, tín hiệu tối thiểu nào, học từ vài task đầu, giúp router đọc đúng yêu cầu của task chưa gặp mà không cần dữ liệu cũ? Và vì sao học “nhìn vào đâu” chuyển được sang task mới, còn học “hướng nào trong embedding” thì không?**

Trước khi thiết kế method, cần một bộ dữ liệu thoả cả ba điều kiện:

1. **Đúng là vấn đề của CL.** Train chung xác định được yêu cầu, còn học tuần tự thì không.
2. **Baseline đơn giản thất bại.** Yêu cầu không nằm ở vị trí cố định, và lúc test không biết ranh giới.
3. **Route sai làm giảm EM.** Nếu expert nào cũng trả lời gần như nhau, routing không đáng làm.

Nên kiểm tra điều kiện 3 trước, vì nó rẻ nhất và có thể dừng cả hướng này. Chạy các LoRA đã có trên mọi cặp yêu cầu × nội dung trong nhóm cảm xúc và NLI, không cần train thêm.

## Cách đo và giới hạn

- **Dữ liệu.** Encoder T5-Large đóng băng, 15 task Long Sequence, 360 câu mâu thuẫn và 240 câu vừa mâu thuẫn vừa viết lại. Các câu này là câu ghép.
- **Hai nhánh dữ liệu công bằng.** Cùng thân câu, cùng số câu, cùng 240 bước, cùng bộ phân loại. Chỉ khác dòng chỉ dẫn đi kèm.
- **Khác với bảng 20 lần chạy cũ của tôi.** Ở bảng cũ, nhánh đối chứng có nhiều dữ liệu hơn và trọng số attention khởi tạo bằng 0, nên khoảng 91,1 đến 100% là quá đẹp. Với dữ liệu bằng nhau và khởi tạo ngẫu nhiên, khoảng này là 52,8 đến 100%. Mức thấp nhất xảy ra khi chỉ học từ 2 task đầu.
- **Extractor.** Một lớp gộp, sau đó một phép chiếu tuyến tính khởi tạo bằng ma trận đơn vị. Tăng tốc độ học của phép chiếu lên 10 lần, mean pooling có đối chứng cũng chỉ đạt 46,8%.
- **Giao thức.** Các task đầu được học cùng lúc. Đây là giả định có giai đoạn khởi tạo nhiều task, phải khai báo trong paper.
- **Chưa làm.** Chưa chạy expert, chưa thử backbone khác, chưa thử 2×2 trên SGD.
- **Mã và số liệu.** Bảng 2×2 nằm trong factorial.py và ket\_qua\_2x2.txt. Các phép thử H1 đến H3 trước đó nằm trong h123.py và ket\_qua\_h123.txt.

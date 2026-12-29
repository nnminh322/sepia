# Khi nào nên kế thừa LoRA trong học liên tục?

**Đề xuất nghiên cứu cho bản nộp lại của SigRoute**  
T5-Large, chuỗi tác vụ phân loại văn bản, không lưu lại ví dụ cũ

## Câu hỏi trung tâm

Khi nhận n ví dụ có nhãn của một tác vụ mới, ta có thể quyết định sớm nên dùng lại một expert cũ, học thêm một LoRA nhỏ trên expert đó hay học một LoRA độc lập? Mục tiêu là giảm số tham số và công sức huấn luyện mà vẫn giữ được chất lượng sau khi chọn đường suy luận.

**Đề xuất.** Mỗi tác vụ giữ một đường trả lời bất biến. Khi học, hệ thống dùng một phần dữ liệu hiện tại để đo lợi ích của biểu diễn cũ, sau đó so hai lần cập nhật ngắn trên đúng các minibatch như nhau. Khi suy luận, một bộ định tuyến Mahalanobis chọn đường đã lưu. Không truy cập lại dữ liệu cũ.

**Điều cần chứng minh.** Trước hết phải tìm được trường hợp mà học phần dư tốt hơn cả dùng lại và học độc lập. Sau đó mới đánh giá liệu quyết định sớm có giữ được lợi ích ấy ở chi phí thấp hơn việc huấn luyện thử mọi phương án. Nếu không tìm thấy vùng này, câu hỏi còn giá trị là khi nào có thể bỏ qua việc cấp LoRA mới.

## Working title

**When Should a New Task Inherit a Frozen LoRA? Early Decisions for Replay-Free Continual Learning**

## Abstract

A frozen adapter can help a new task even when further training on top of it is unnecessary. We propose to separate these two effects in replay-free continual text classification. First, we measure how much a source adapter improves prediction beyond a frozen backbone and a linear readout trained on the same source labels. Second, we ask when a small residual adapter outperforms both frozen reuse and independent adaptation. We will compare these alternatives on shared target examples using short, paired training runs. Evaluation will separate source selection from inference routing, track errors on old tasks, and account for search, training, storage and inference costs. The central test is whether early decisions reduce the cost of learning a task without sacrificing final performance relative to simpler policies.

**Trạng thái.** Các quan sát về expert đóng băng là kết quả thăm dò. Kiến trúc phần dư, quy tắc chọn nhánh và tiêu chí xác nhận dưới đây là đề xuất nghiên cứu. Chưa có kết quả huấn luyện xác nhận cho ba nội dung này.

## 1. Từ SigRoute đến bài toán học tác vụ mới

Bản nộp AAAI-27 nghiên cứu định tuyến expert khi thiếu task ID. Meta-review ghi nhận thiết kế nhất quán nhưng đặt câu hỏi về độ mới, đối chứng, chi phí thực và khả năng phân biệt các tác vụ nhận đầu vào giống nhau. Cách sửa có ý nghĩa nhất là tách nơi tạo ra lợi ích khỏi nơi hệ thống có thể đánh mất lợi ích đó. [D1]

### Hai thời điểm phải ra quyết định

| Thời điểm | Dữ liệu được phép dùng | Quyết định và tiêu chí |
|---|---|---|
| Tác vụ t xuất hiện | Ranh giới tác vụ đã biết, n nhãn mới và kho tham số cũ | Chọn nguồn và cách học. Đo chất lượng khi cấp đúng đường, số nhãn, thời gian và bộ nhớ tăng thêm. |
| Một câu hỏi đến | Nội dung và chỉ dẫn tự nhiên. Không có task ID hoặc nhãn đúng | Chọn một đường đã lưu. Đo cả khả năng định tuyến và chất lượng câu trả lời của toàn hệ thống. |

### Vì sao hạ vai trò của router?

Trên 720 câu chẩn đoán với prompt gốc, Mahalanobis một tâm dùng covariance chung có 0 lỗi ID và trả lời đúng 605 câu. Với 192 nội dung, mỗi nội dung mang hai yêu cầu trả lời, chỉ 10 nội dung có kết quả đúng ở cả hai yêu cầu. Hai phép kiểm tra đo những điều kiện khác nhau. Tín hiệu nhận dạng benchmark dễ khai thác có thể che lấp lỗi chọn đường. [D2]

Vì vậy, giữ router đơn giản và kiểm tra cả prompt thay đổi. Loại mixture, copula, KD theo cạnh tranh và trọng số hình học khỏi phương pháp mặc định. Chỉ đưa lại dưới dạng đối chứng riêng khi cần phân tích bản nộp cũ.

### Trường hợp dẫn đường

Một expert IMDb đã học nhãn Good và Bad. Yelp cần năm mức đánh giá. Nếu một bộ đọc mới trên IMDb đã phân biệt tốt cả năm mức, huấn luyện LoRA nữa có thể tốn tài nguyên và làm giảm chất lượng. Nếu expert chỉ giúp nhận ra dấu cảm xúc, còn khó phân biệt mức độ, học thêm phần dư có thể hữu ích. Nếu T5 đã làm tốt hơn cả hai, hệ thống nên được phép bỏ qua nguồn. Cả ba khả năng phải cùng xuất hiện trong thiết kế thực nghiệm.

**Vì sao cần bối cảnh học liên tục?** Quyết định hôm nay thay đổi kho có thể sử dụng ngày mai. Nếu luôn dùng lại, hệ thống có thể thiếu một nguồn mới cho tác vụ về sau. Nếu luôn cấp LoRA, kho tăng ở mọi bước. Không thể dùng bảng kết quả của từng cặp độc lập để quyết định phương án nào tốt hơn trên cả chuỗi.

## 2. Bằng chứng dẫn tới giả thuyết

### 2.1. Dùng lại và tiếp tục cập nhật có thể cho kết quả trái chiều

Bốn phép thử O4 dùng 128 nhãn đích, hai lượt rút và hai seed. Bảng 1 báo accuracy buộc chọn trên toàn bộ test của từng cặp. Nhánh khởi tạo chép cả hai thừa số LoRA rồi cập nhật. Cột cuối học đầu đọc hiệu chỉnh điểm nhãn trên expert bất biến. [D3]

| Nguồn → đích | Độc lập | Khởi tạo từ nguồn | Dùng trực tiếp | Nguồn + đầu đọc |
|---|---:|---:|---:|---:|
| IMDb → Yelp | 43,88 | 40,62 | 40,36 | 60,29 |
| Yelp → Amazon | 44,92 | 56,12 | 56,25 | 59,64 |
| MNLI → RTE | 81,12 | 80,34 | 82,55 | 83,33 |
| MNLI → CB | 93,75 | 93,30 | 82,14 | 92,86 |

*Bảng 1. Đơn vị %. Các cột dùng cách đọc đầu ra khác nhau. Khoảng cách giữa chúng đặt ra câu hỏi nghiên cứu, chưa định lượng riêng tác dụng của LoRA.*

Trên Amazon, khởi tạo từ Yelp cao hơn học độc lập 11,20 điểm nhưng gần bằng dùng Yelp trực tiếp. Trên Yelp, việc khớp lại đầu ra thay đổi kết quả nhiều hơn tiếp tục cập nhật expert. Vì vậy chỉ so với LoRA độc lập có thể ghi công cho việc học thêm một lợi ích đã có ngay từ đầu.

### 2.2. Kết quả trên 14 tác vụ phụ thuộc vào baseline

| Đặc trưng thêm vào T5 | 14 đích | 4 cảm xúc | 10 còn lại |
|---|---:|---:|---:|
| Phép chiếu từ T5 sang bốn PC nguồn | +1,26 | +3,90 | +0,21 |
| Điểm của đầu đọc học từ nhãn nguồn | +1,39 | +4,83 | +0,01 |
| Bốn PC khi thực sự chạy LoRA nguồn | +2,51 | +8,41 | +0,15 |

*Bảng 2. Chênh lệch điểm phần trăm so với T5 trong turn8. Mỗi task có trọng số bằng nhau. Cột cuối tăng 4,52 điểm với LoRA khi nền chỉ có encoder, nhưng tăng 0,15 khi thêm decoder. [D4]*

Đường học riêng trên Yelp và Amazon cho thấy lợi ích của phép chiếu giảm từ +8,2 và +10,4 điểm ở 32 nhãn xuống +1,1 và +1,4 ở 512 nhãn. Đây là hai đích, một loại phép chiếu và nền chỉ có encoder. Chưa thể suy rộng sang mọi expert hoặc nhánh phần dư.

**Giả thuyết cạnh tranh.** Nếu T5 đã phân biệt tốt các nhãn đích, không gian để nguồn cải thiện rất nhỏ. Ghi riêng mức lỗi của T5 trước khi so giữa các họ. Đánh giá thêm trên các cặp có mức lỗi nền tương đương để phân biệt ảnh hưởng của họ tác vụ với ảnh hưởng của mức trần.

## 3. Expert bổ sung gì ngoài nhãn nguồn?

Bảng 2 dùng kho LoRA lịch sử. Đầu đọc nguồn của IMDb và Yelp trong phép so sánh 320 câu đã dùng cả 192 dòng test của nguồn, ngoài 128 câu train. Việc chọn nguồn trước đó còn dùng 32 nhãn đích, giao một phần với 64 nhãn học đầu đọc. Không dùng thí nghiệm này để khẳng định lợi thế ở ngân sách bằng nhau. [D4]

### 3.1. Kiểm tra lại cùng 128 câu train nguồn

Trong phép kiểm tra riêng, LoRA và đầu đọc nguồn học đúng cùng 128 ví dụ. T5 cung cấp encoder và trạng thái đầu decoder. Đầu đọc hồi quy ridge đích có thể dùng thêm điểm của bộ đọc tuyến tính nguồn L, toàn bộ trạng thái decoder của LoRA thật S hoặc LoRA hoán vị nhãn P. Không dùng thêm mẫu đích không nhãn. Mỗi lựa chọn có thể bỏ khối phụ theo kiểm tra chéo trên train. [D5]

| Đích | n | T5 | T5 + L | T5 + L + P | T5 + L + S | Lợi ích của S [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Yelp | 32 | 34,38 | 38,80 | 44,01 | 48,70 | +9,90 [5,60 đến 14,19] |
| Yelp | 64 | 46,35 | 43,49 | 46,09 | 51,95 | +8,46 [3,78 đến 12,89] |
| Yelp | 128 | 50,78 | 52,08 | 52,60 | 59,38 | +7,29 [2,47 đến 11,85] |
| Amazon | 32 | 38,54 | 43,23 | 43,23 | 48,44 | +5,21 [2,86 đến 7,68] |
| Amazon | 64 | 45,31 | 45,83 | 46,09 | 55,21 | +9,38 [5,34 đến 13,28] |
| Amazon | 128 | 48,70 | 51,82 | 50,65 | 55,47 | +3,65 [−1,17 đến 8,46] |

*Bảng 3. Accuracy %, cột cuối trừ T5 + L trước khi làm tròn. Khoảng mô tả bootstrap 4.000 lần theo 192 câu test sau khi lấy trung bình hai seed × hai lượt rút. Không coi bốn tổ hợp là bốn test độc lập.*

### 3.2. Kết luận được phép rút ra

Các kết quả ủng hộ việc kiểm tra giá trị của expert khi đã có một đối chứng tuyến tính học từ nhãn cũ. So sánh với P giúp kiểm soát kích thước đặc trưng và số cấu hình thử. Khoảng trên Amazon tại n = 128 vẫn chứa 0. Hai nguồn được ấn định trước, đều cùng họ với đích. Chưa chứng minh hệ thống tự chọn được nguồn hoặc phần dư có ích.

**Mốc phân biệt.** Trên Yelp ở 32 nhãn, thêm quyền dùng S hơn L 9,90 điểm nhưng hơn nhánh có P 4,69 điểm. Hai hiệu trả lời hai câu hỏi khác nhau. Chênh lệch so với nhánh xáo giúp kiểm tra vai trò của liên kết câu và nhãn ở nguồn. Không diễn giải toàn bộ 9,90 điểm là tri thức mới mà T5 trước đó chưa có.

## 4. Câu hỏi nghiên cứu và đại lượng cần đo

Xét một ngân sách n nhãn và cùng tập đánh giá đích chưa dùng để học. Rₜ(a;n) là rủi ro của thủ tục a khi cấp đúng đường suy luận. Để ra quyết định, dùng trung bình negative log-likelihood (NLL) theo câu, đơn vị nat. Báo accuracy riêng bằng điểm phần trăm. Mọi hiệu dưới đây dương khi phương án được nghiên cứu tốt hơn.

### RQ1. Biểu diễn nguồn còn giúp khi đã có T5 và nhãn cũ?

B là đặc trưng T5 đóng băng. Lₛ là điểm lớp của đầu đọc nguồn học từ cùng dữ liệu với LoRA s. Sₛ là trạng thái decoder khi bật LoRA ấy trên câu đích. Định nghĩa giá trị có điều kiện theo cách tiếp cận conditional probing. [P1]

> Uₜ(s;n) = Rₜ(B, Lₛ, n) − Rₜ(B, Lₛ, Sₛ, n)

**H1.** Trên các cặp cần phân biệt cùng một thuộc tính, U có thể dương ngay cả khi nguồn và đích dùng nhãn khác nhau. Thử thêm nguồn xáo, nguồn khác họ và đặc trưng T5 nhiều tầng. Nếu tín hiệu biến mất trước các đối chứng này, thu hẹp kết luận về nguồn gốc lợi ích.

### RQ2. Khi nào việc học phần dư tạo thêm giá trị?

Fₛ là cách đọc đóng băng có Sₛ. F* là phương án đóng băng tốt nhất trong tập ứng viên đã quy định, kể cả T5 và phương án chỉ dùng Lₛ. I₈ là LoRA độc lập hạng 8. R₂,ₛ là nhánh phần dư hạng 2 trên nguồn s. Xác định riêng hai hiệu để thấy residual thua ở đâu.

> ΔF = Rₜ(F*) − Rₜ(R₂,ₛ)      ΔI = Rₜ(I₈) − Rₜ(R₂,ₛ)  
> Gₜ(s;n) = min(ΔF, ΔI)

F* trong phân tích hậu nghiệm lấy min rủi ro thật của các đường đóng băng được so. Khi vận hành, chỉ được ước lượng đường tốt nhất trên train. Dùng min trên test để dựng cận tham chiếu làm ngưỡng khó hơn và có thiên lệch do chọn cực trị.

**H2.** Hai lần học thử ghép cặp giúp phát hiện G dương tốt hơn cách chỉ dùng U. Nguồn có U cao vẫn có thể đã đủ tốt để giữ nguyên. Nguồn có U thấp có thể trở nên hữu ích sau thích nghi. Không loại cứng nguồn vì U âm trong một lần đo.

**Kiểm tra hệ thống.** Cuối cùng, đo mức tổn thất do chọn sai phương án, chi phí thực và độ giảm chất lượng trên tác vụ cũ khi không có task ID. Đây là điều kiện để biến kết quả theo cặp thành đóng góp cho continual learning.

## 5. Kiến trúc và trạng thái được phép lưu

### 5.1. Kho tham số không replay

Đóng băng T5-Large W₀. Mỗi tác vụ lưu danh sách nhãn, đầu đọc đích, thông số chuẩn hóa, thống kê định tuyến và một mô tả đường tính toán. Khi còn dữ liệu của tác vụ s, khớp thêm Lₛ trên T5 gốc với đúng nhãn nguồn bằng ridge đa lớp. Lưu trọng số, bias và thông số chuẩn hóa. Xóa đặc trưng theo từng câu, dự đoán theo câu và trạng thái optimizer khỏi hệ thống trước khi nhận tác vụ sau.

**Quy tắc một tầng.** Chỉ LoRA độc lập đã chốt mới được làm nguồn cho residual. Tác vụ đầu học I₈ để tạo nguồn đầu tiên. Đường dùng lại trỏ tới nguồn gốc. Đường phần dư lưu tham chiếu tới nguồn và hai thừa số của riêng nó. Không lấy một tổng đã ghép làm cha của tổng tiếp theo. Đổi lại, kiến thức riêng của phần dư không được làm cha trong thiết kế chính. Đo tổn thất này bằng thí nghiệm về độ phủ của kho.

### 5.2. Các phương án cạnh tranh

| Đường | Cập nhật ở mỗi phép chiếu q/v | Học khi nhận đích |
|---|---|---|
| B hoặc B + Lₛ | Không có | Đầu đọc đích trên T5, có thể thêm điểm từ Lₛ |
| Fₛ, dùng lại | Mₛ bất biến | Đầu đọc mới có thêm hₛ |
| I₈, độc lập | B₈A₈ | LoRA hạng 8 và đầu đọc |
| R₂,ₛ, phần dư | αMₛ + B₂A₂ | Một hệ số toàn nhánh, LoRA hạng 2 và đầu đọc |

> W(t, ℓ) = W₀(ℓ) + α Mₛ(ℓ) + B₂(ℓ) A₂(ℓ)

Mỗi lớp ℓ có cặp thừa số riêng. Ký hiệu B₂ là thừa số hạng 2, khác với khối đặc trưng B của backbone. Mₛ đã chứa hệ số scale gốc. Cập nhật mới dùng cùng hệ số nhân 4 cho mọi hạng, gộp vào ký hiệu BA. Khởi tạo thừa số B bằng 0, Aᵣ ngẫu nhiên theo cấu hình LoRA hiện có. Khởi tạo α = 1 và chiếu về [0,1] sau mỗi bước. Đây là hệ số trộn nguồn. Khi α = 0, nhánh còn hạng 2, nên cần đối chứng I₂ riêng.

### 5.3. Cùng cách đọc đầu ra

Với tập nhãn hợp lệ của task đang xét, dùng softmax tuyến tính trên các khối đã chuẩn hóa RMS. B gồm mean pooling encoder cuối và token đầu decoder gốc. Khối tùy chọn là điểm Lₛ và trạng thái token đầu của đường đang chạy. Giữ B và Lₛ giống nhau khi so Fₛ, I và R. I có phiên bản thuần B, không nhận Lₛ, để đo tổng lợi ích của lịch sử. Không đưa hₛ riêng vào nhánh R ngoài biểu diễn của đường đã ghép.

## 6. Quy tắc quyết định sớm

### 6.1. Chọn nguồn trước khi chọn hành động

Chia support thành T và V theo nhóm nội dung, xấp xỉ 75% và 25%. Không thêm nhãn ngoài n. Trên T, dùng ba fold chung để xếp các nguồn đủ điều kiện theo NLL của B + Lₛ. Vì điểm Lₛ dùng chung T5 gốc nên bước này chỉ cần một lần trích đặc trưng T5. Giữ tối đa hai nguồn tốt nhất. Nếu một fold thiếu lớp, vẫn giữ đủ chiều đầu ra và ghi nhận sự kiện.

Trên cùng các fold T, bật lần lượt tối đa hai LoRA đó, khớp đầu đọc Fₛ rồi chọn nguồn có NLL thấp nhất. Ghi U ngoài fold của mỗi nguồn. Khi bằng điểm, ưu tiên tác vụ đến trước. Tất cả lựa chọn nguồn và siêu tham số đầu đọc kết thúc trước khi mở V. Kiểm tra việc bỏ sót nguồn bằng một phép vét cạn ngoại tuyến.

### 6.2. So sánh ghép cặp trên V

| Bước | Phép tính | Thông tin trả về |
|---|---|---|
| 1. Mốc đóng băng | Trên T, học B, B + Lₛ và Fₛ. Chọn đường đóng băng tốt nhất bằng các fold T. | NLL từng câu của ba mốc trên V và ước lượng U. |
| 2. Hai lần học ngắn | Từ cùng phiên bản kho, cho I₈ và R₂,ₛ học q bước trên cùng các minibatch T. | Hai vector NLL trên đúng V sau q bước. |
| 3. So biên lợi ích | Lấy loss của từng đối thủ trừ loss residual theo từng câu, rồi tính trung bình và sai số chuẩn của hiệu. | Hai biên so với đường đóng băng và I₈. |
| 4. Chốt đường | Dùng quy tắc dưới đây. Bỏ bản học thử, khởi động lại lựa chọn trên toàn bộ n câu. | Chỉ ghi đường thắng vào kho vận hành. |

**Quy tắc đề xuất.** Chọn R khi cả hai biên đều lớn hơn một sai số chuẩn ghép cặp. Nếu không, chọn I₈ khi nó hơn đường đóng băng trên một sai số chuẩn. Các trường hợp còn lại chọn đường đóng băng. Nếu V có nhóm lặp, tính hiệu trung bình trong từng nhóm rồi dùng nhóm làm đơn vị. Khi V có dưới hai nhóm, giữ đường đóng băng và báo thiếu dữ liệu.

Một sai số chuẩn là quy tắc ưu tiên phương án đơn giản, không phải kiểm định ý nghĩa. Báo thêm ngưỡng 0 và 2 trong phân tích độ nhạy. Quy tắc không được nhìn điểm cuối hoặc kết quả test. Nếu tín hiệu sớm không dự báo được thứ hạng cuối, bỏ quy tắc dù G dương.

**Ví dụ minh họa.** Giả sử NLL của F, I và R lần lượt bằng 0,62, 0,56 và 0,53. Hai biên của R là 0,09 và 0,03. Nếu sai số chuẩn tương ứng là 0,02 và 0,04, biên thứ hai chưa đủ lớn. Nếu sai số chuẩn của F trừ I là 0,02 thì chọn I. Đây là ví dụ số giả định.

## 7. Cơ sở lý thuyết và giới hạn của dự báo

### 7.1. Vì sao nguồn cũ có thể giúp bộ đọc tuyến tính?

Với đặc trưng đã tâm hóa E và phép chiếu C = EM, một bộ đọc trên [E, aC] tạo ra cùng lớp hàm tuyến tính như bộ đọc trên E. Tuy vậy, với hệ số hiệu dụng w = u + aMv, chi phí L2 tối thiểu trên hai khối tham số bằng

> min ‖u‖² + ‖v‖² = wᵀ(I + a²MMᵀ)⁻¹w, với u + aMv = w.

Đặt D = [I, aM]. Nghiệm chuẩn nhỏ nhất của Dθ = w là Dᵀ(DDᵀ)⁻¹w. Thay vào bình phương chuẩn cho biểu thức trên. Nguồn có thể giúp chọn hướng đáng tin khi ít nhãn. Không suy ra lợi ích tất yếu biến mất ở một số mẫu cố định. Với expert phi tuyến thật, đẳng thức về lớp hàm không còn tự động đúng.

### 7.2. Khi nào phần dư có cơ hội thắng?

Trong một lớp tuyến tính với cập nhật tối ưu M* và ma trận mômen bậc hai đầu vào Σ, sai số xấp xỉ tốt nhất của một phần dư hạng r được đo bằng

> min tr(DΣDᵀ), với D = M* − αMₛ − BA và rank(BA) ≤ r.

Nếu phần còn lại tập trung trên ít hướng có năng lượng lớn theo Σ, nguồn có thể tiết kiệm hạng cần học. Với cùng r, α = 0 cho phép lặp lại nghiệm độc lập. Điều này không bảo đảm R₂ thắng I₈, cũng không bảo đảm tối ưu bằng gradient tìm được nghiệm tốt hay tổng quát hóa tốt hơn. Không dùng chênh lệch phổ hai checkpoint làm tiêu chí chọn nguồn. [D6]

### 7.3. Sai số khi ra quyết định sớm

Gọi ℓ̂ₐ là NLL thử và ℓₐ là rủi ro cuối của mỗi hành động trong cùng tập ứng viên. Nếu mọi |ℓ̂ₐ − ℓₐ| ≤ ε và lựa chọn lệch khỏi min thử không quá τ, thì

> ℓ(chọn) − min ℓ ≤ 2ε + τ.

Bất đẳng thức theo ba bước thay rủi ro thật bằng ước lượng ở hai đầu và cộng sai lệch khi chọn. Với quy tắc hai biên, đo τ thực tế sau quyết định. Đây là kiểm tra điều kiện, không phải bảo đảm ε nhỏ. Tách sai số do rút gọn nguồn khỏi sai số chọn hành động. Đo cả số lần đảo hạng từ q tới cuối, nhất là khi warm start chỉ giúp giai đoạn đầu.

## 8. Thiết kế thí nghiệm và chống rò rỉ

### 8.1. Hai chế độ đánh giá bổ sung nhau

**Kho cố định.** Mỗi tác vụ nguồn có một I₈ độc lập và Lₛ học cùng dữ liệu, cùng phiên bản T5. Với từng đích chỉ xét prefix hợp lệ. Cùng kho cho mọi phương pháp để đo U, G và sai số quyết định. Đo theo cặp ở chế độ này chưa phải kết quả học liên tục trọn chuỗi.

**Kho phát triển theo chính sách.** Khởi động mới từng chuỗi. Chỉ ghi những gì chính sách thực sự chọn. Các expert huấn luyện riêng để đối chứng không được nhập vào kho này. Sau mỗi tác vụ đánh giá lại prefix qua router và qua đường đúng. Báo số nguồn đủ điều kiện, số lần dùng lại, số residual và số expert độc lập theo thời gian.

### 8.2. Phân chia dữ liệu

| Vai trò | Dữ liệu và cách dùng |
|---|---|
| Phát triển | Long Sequence O4 và bốn cặp đã phân tích. Dùng để gỡ lỗi, chọn mặc định và ước lượng chi phí. Kết quả O4 cũ không xác nhận giả thuyết mới. |
| Xác nhận | Rút nhóm train chưa dùng cho phát triển làm tập chấm khóa riêng trước huấn luyện, đối chiếu danh sách mẫu lịch sử. Dùng O3 và một thứ tự hoán vị cố định. Thay thứ tự không tự tạo ra dữ liệu mới. |
| Kiểm tra mở rộng | Thêm một họ tác vụ chưa dùng để chọn phương pháp hoặc một backbone khác nếu có dữ liệu và tài nguyên. Thiếu phép kiểm tra này thì giới hạn tuyên bố ở T5 và benchmark đã đo. |

Khóa danh sách nhóm nội dung và hash token trước khi rút support. Loại trùng với train của nguồn và đích, nhóm MultiRC theo đoạn văn. Tạo lại kho từ đầu sau khi loại tập khóa, không dùng checkpoint lịch sử nếu không chứng minh được tập học. Không lấy dev trùng test. Nếu không chứng minh được tập mới, ghi rõ là tái đánh giá có kiểm soát.

### 8.3. Ngân sách và đơn vị lặp

Mốc chính là 128 nhãn mỗi đích. Đo thêm 32 và 64. Mốc 512 và toàn bộ train còn lại chỉ dùng khi đủ dữ liệu. CB có 250 câu train và COPA có 400 trước lọc. Không nhân bản mẫu để đạt ngân sách. So đường học trên giao các task hợp lệ. Dự kiến ba seed mô hình × ba lượt rút, dùng cùng mẫu cho các nhánh và không chọn seed theo test.

**Nguồn lực công bằng.** Với mỗi n, xây dựng lại chuỗi chính sao cho mọi task chỉ dùng n nhãn khi đến lượt. Trong phép thử cơ chế riêng, giữ nguồn ở 128 nhãn và chỉ thay đổi n của đích. Báo hai chế độ riêng. Mọi nhãn dùng để chọn nguồn đều nằm trong n. Nếu một task không đủ mẫu sau lọc, ghi số mẫu thực và không đưa vào so sánh ngân sách cố định đó.

## 9. Đối chứng và cách đánh giá

### 9.1. Những so sánh có thể bác bỏ giả thuyết

| Câu hỏi | Đối chứng bắt buộc | Diễn giải khi thất bại |
|---|---|---|
| Expert giúp ngoài nhãn cũ? | B, B + Lₛ, B + Lₛ + Pₛ, B + Lₛ + Sₛ. Giữ số mẫu nguồn, kích thước tìm kiếm và lịch đánh giá tương ứng. | Nếu không hơn Lₛ và Pₛ, chưa quy lợi ích cho biểu diễn học từ nhãn đúng. |
| Cần sửa biểu diễn? | Fₛ, I₂, I₈, I₁₀, warm start hạng 8, R₂ với α học, α = 1 và α = 0. | Nếu chỉ hơn I₂, giới hạn kết luận ở tiết kiệm tham số học thêm. I₁₀ kiểm tra lợi thế tổng hạng. |
| Tìm đúng nguồn? | Chọn theo NLL trên T, theo U, theo Lₛ, ngẫu nhiên và vét cạn trong prefix. | Nếu lọc sớm loại nguồn có G cao nhất, đo chi phí bỏ sót. Không đổ lỗi cho residual. |
| Học thử có đáng giá? | Luôn dùng lại, luôn I₈, luôn R₂, CV giữa các đường đóng băng, chọn theo U, chọn loss thử nhỏ nhất và huấn luyện đủ mọi nhánh. | Nếu cách rẻ hơn đạt cùng chất lượng và chi phí thấp hơn, bỏ quy tắc phức tạp. |

Dùng cùng loại đầu đọc và cùng n cho các đường trong mỗi họ so sánh. Nhánh xáo chỉ phục vụ phân tích ngoại tuyến. Kiểm tra thêm việc dùng toàn bộ h so với PCA và điểm nhãn. Báo cả phiên bản I₈ được dùng Lₛ để cô lập tác động của Mₛ.

### 9.2. Đánh giá thống kê

Báo U, hai biên tạo G và G cho từng đích. Với chính sách, báo regret là rủi ro cuối của lựa chọn trừ rủi ro nhỏ nhất đạt được khi huấn luyện đầy đủ các ứng viên. Oracle dùng cho chấm hậu nghiệm. Báo riêng regret trong danh sách rút gọn và so với toàn kho.

Trung bình đều theo task. Ghép cặp trên cùng câu, seed, lượt rút và thứ tự. Khi ước lượng khoảng 95%, lấy lại mẫu theo task, giữ các lần xuất hiện của cùng task qua thứ tự đi cùng nhau, sau đó lấy lại các lượt rút và seed ghép cặp. Báo cả phân bố từng task và độ nhạy bỏ từng họ. Với ít họ và các prefix phụ thuộc nhau, không diễn giải khoảng này như bảo đảm trên tác vụ bất kỳ. Khóa trước đối chứng chính, tách các so sánh khám phá.

**Đối chứng chỉ dùng U.** Với cùng nguồn được chọn trên T, nếu U ước lượng trên V dương thì giữ Fₛ, nếu không thì dùng I₈. Thêm một biến thể chọn R thay Fₛ khi U dương. Chọn trước biến thể mạnh hơn trên O4, khóa trước xác nhận. So thêm với chọn NLL thử nhỏ nhất trên đúng ba đường để cô lập giá trị của quy tắc ghép cặp.

## 10. Từ chất lượng từng nhánh đến chất lượng toàn chuỗi

### 10.1. Kiểm tra khả năng giữ tác vụ cũ

Trích embedding bằng encoder tắt adapter. Ưu tiên một tâm mỗi tác vụ và covariance chung có shrinkage, cập nhật bằng số đếm, trung bình và tổng tích chéo. Không lưu embedding từng câu trong kho. So với prototype L2, nearest centroid cosine, Mahalanobis và cấp đúng đường. Khi có thể, thêm router semantic hoặc nhiều tâm trên cùng tập expert.

Ký hiệu a(t,i) là accuracy của tác vụ i sau khi học đến t. Tính riêng khi được cấp đúng đường và khi tự định tuyến. Khi route nhầm, dùng chính bộ nhãn của đường được chọn. So chuỗi đáp án thay vì so chỉ số lớp. Không cấp bộ nhãn thật của tác vụ cho bộ định tuyến.

> AP(t) = (1/t) Σᵢ≤ₜ a(t,i)  
> BWT = (1/(T−1)) Σᵢ<T (a(T,i) − a(i,i))

Báo hai bộ AP và BWT. Với đường cũ đóng băng, giữ cả chuẩn hóa, nhãn, hệ số và phiên bản tham số. So hash và dự đoán ở chế độ xác định. Khi oracle đổi ngoài dung sai số học, dừng để tìm sai lệch triển khai. Khi chỉ router đổi, phân tách câu đúng thành sai và sai thành đúng. Thử prompt gốc, paraphrase, cùng nội dung khác chỉ dẫn. Đo cả hai câu cùng đúng trong mỗi cặp.

### 10.2. Chi phí thực và chi phí cơ hội

| Thành phần | Cách hạch toán |
|---|---|
| Bộ nhớ tăng thêm | 144 phép chiếu 1.024 × 1.024 cho 294.912 tham số mỗi đơn vị hạng. I₈ thêm 2.359.296. R₂ thêm 589.824 và một α. Tính thêm mọi head, Lₛ, router, metadata và bản ghép cache. |
| Học và chọn | Đo riêng thời gian trích B, thử nguồn, khớp head, hai pilot, học lại và đánh giá. Báo số token, GPU-giờ, đỉnh bộ nhớ và chi phí ghép adapter. |
| Suy luận | Đo p50, p95, câu/giây, kích thước cache, truyền CPU–GPU, lô 1 và 16. Tính cả encoder gốc, decoder gốc và lượt chạy có adapter nếu cần. |

Thử kho 1, 5, 10, 15 task thật. Nếu mô phỏng kho 32–128 bằng bản sao, chỉ dùng để đo thời gian và bộ nhớ. Không suy diễn độ chính xác của router. Trường hợp xấu nhất vẫn tăng tuyến tính theo số task.

## 11. Kế hoạch xác nhận và điều kiện dừng

### Giai đoạn A. Tìm bằng chứng cho phần dư trước

Chạy bốn cặp O4 ở n = 128 với ba seed, ba lượt rút. Huấn luyện Fₛ, I₂, I₈, I₁₀, warm start và R₂ với α học hoặc cố định. So riêng R₂ với F* và I₈. Lưu điểm tại q, 2q, nửa lịch và cuối lịch. Thêm một đối chứng khác họ được ấn định trước cho mỗi đích khi lịch sử cho phép.

**Quyết định A.** Đặt ngưỡng thăm dò là G trung bình dương và G dương ở ít nhất 6/9 tổ hợp trên mỗi cặp. Nếu dưới hai cặp đạt, mở rộng một lần sang toàn bộ 14 đích O4 với lịch cố định. Nếu vẫn dưới hai cặp đạt, bỏ residual khỏi đóng góp chính. Chuyển sang chọn giữa đường đóng băng và LoRA độc lập.

### Giai đoạn B. Kiểm tra quyết định sớm

Trên kho cố định, đo đảo hạng, tỷ lệ bỏ sót nguồn, regret và chi phí ở n = 32, 64, 128. Tách sai số của chọn nguồn khỏi sai số của chọn cách học. Nếu pilot không hơn chính sách chỉ dùng loss đóng băng hoặc chọn theo U ở cùng chi phí, không gọi pilot là đóng góp. Nếu R chỉ giúp lúc đầu, báo hiệu quả mẫu hoặc tốc độ thay cho lợi ích điểm cuối.

### Giai đoạn C. Chạy chuỗi đã khóa

Chốt giao thức, nguồn so sánh, seed, tập chấm, phần cứng và mốc quyết định trước khi mở tập xác nhận. So kho động với thuật toán luôn học độc lập ở n = 128. Dùng AP sau task cuối, lấy trung bình hai thứ tự xác nhận. Đặt mục tiêu thực dụng cho bản kế hoạch đầu tiên là giảm ít nhất 25% tham số tăng thêm toàn hệ thống, với cận dưới 95% của chênh AP tự route lớn hơn −1 điểm so với luôn I₈. Hai mốc này là lựa chọn thiết kế cần khóa trước, không phải kết quả.

**Tiêu chí riêng cho phương pháp chọn.** Cần giảm regret so với chính sách chỉ dựa vào U và rẻ hơn huấn luyện đủ mọi nhánh khi tính toàn bộ chi phí tìm kiếm. Nếu đạt mục tiêu bộ nhớ nhưng thời gian tăng, chỉ tuyên bố tiết kiệm bộ nhớ. Nếu hiệu ứng chỉ xuất hiện trên sentiment, viết kết luận giới hạn ở các cặp đã xác nhận.

### Gói kết quả cần có trước khi viết bài

Một bảng chất lượng và chi phí toàn chuỗi, một bảng U và G theo task, một hình thay đổi theo ngân sách, một hình sai số chọn nhánh và một bảng thất bại khi route. Công bố chia dữ liệu, mã tái lập, seed, cấu hình và nguồn từng baseline. Không trộn số lấy từ paper khác với kết quả chạy lại.

## 12. Định vị với nghiên cứu trước

### Phần đóng góp cần kiểm chứng

Conditional probing đã đặt vấn đề đo giá trị ngoài một biểu diễn nền. Các phương pháp continual learning đã có cơ chế phối hợp module, dùng lại adapter và chọn cách mở rộng. Phép cộng LoRA, hệ số α, PCA hoặc tiêu chuẩn một sai số chuẩn riêng lẻ chưa tạo ra tuyên bố độ mới thuyết phục. [P1–P5]

Đóng góp dự kiến là một phép kiểm tra tách được khả năng dùng lại khỏi lợi ích thích nghi, cùng bằng chứng liệu hai lần chạy ngắn trên dữ liệu hiện tại có đủ để quyết định cách phân bổ tham số trong kho không replay. Đánh giá quyết định ấy bằng regret, chất lượng sau routing và chi phí toàn chuỗi. Nếu một baseline CV đơn giản thắng, kết quả khoa học còn lại là ranh giới của lợi ích kế thừa.

### Các công trình phải đối chiếu

| Nguồn | Câu hỏi cần phân biệt trong bài |
|---|---|
| [P1] Conditional Probing và [P2] V-information | Phần lợi phụ thuộc vào họ bộ đọc, n và baseline. U là ước lượng thực nghiệm, không phải thước đo lượng tri thức tuyệt đối. |
| [P3] MoCL và SAPT | Khi đã có thể phối hợp module, chọn một nguồn và đôi khi không thêm module có tạo ra lợi thế về chi phí và chất lượng không? |
| [P4] LiteLoRA, TORA và READ | So cơ chế quyết định, thời điểm cần dữ liệu đích, quyền dùng bộ nhớ cũ, chi phí tìm nguồn và khả năng giữ đường trả lời. Đây là nhóm ưu tiên khi kiểm tra độ mới. |
| [P5] MSA và Feature Kernel Distillation | Có thể dùng quan hệ hình học để phân tích hoặc làm đối chứng. Không mặc định khoảng cách hình học dự báo G. |

**Cách trả lời reviewer cũ.** Với baseline như PFD, chỉ so trực tiếp sau khi khớp dữ liệu, thứ tự, backbone, ngân sách và scorer. Nếu mở rộng sang SuperNI, ghi rõ task nào dùng accuracy, task nào dùng ROUGE-L và tách số công bố khỏi chạy lại. Bản chính hiện giới hạn ở phân loại tập nhãn hữu hạn. Không tuyên bố đã giải quyết sinh tự do, task không rõ ranh giới hoặc mở rộng vô hạn.

**Phạm vi rà soát.** Danh sách dưới đây xuất phát từ các tài liệu đã khảo sát trong hồ sơ. Trước khi khẳng định tính mới, đọc toàn văn và kiểm tra mã của các phương pháp gần nhất trên cùng thiết lập. Không sử dụng tuyên bố “đầu tiên” ở giai đoạn đề xuất.

## Phụ lục A. Cấu hình và phép thử đầu tiên

Các giá trị sau là mặc định đề nghị để bắt đầu phát triển, không phải siêu tham số đã được xác nhận. Đối chiếu với protocol/config.json và kiểm thử trong protocol/selector.py trước khi chạy.

| Mục | Giá trị đề nghị |
|---|---|
| Backbone và đường đọc | T5-Large, q và v trong 144 phép chiếu. Đóng băng T5, dùng trạng thái ở vị trí đầu decoder. Chuẩn hóa từng khối trên phần fit, khóa thông số ở bước 0. |
| Fit đầu đọc | Softmax tuyến tính và bias, phạt L2 chọn trên T theo ba fold với lưới 1 đến 10⁻⁵, mỗi lần chia 10. Khớp lại trên toàn T trước khi đo V. |
| Tối ưu nhánh mới | AdamW, batch 8, 4 epoch, LR khởi đầu 10⁻⁴ cho LoRA và đầu đọc, 10⁻² cho α, weight decay 0, clip gradient norm 1. Tắt dropout trong phép thử chính. Tối ưu CE có cùng phạt đầu đọc. |
| Khởi tạo và lịch | Khớp đầu đọc cho từng đường ở bước 0. Dùng cùng fold, thứ tự batch và seed. Số bước đầy đủ K = 4 × ceil(n/8). Pilot q = max(1, floor(K/8)). |
| Ngoại lệ | Không có cha phù hợp thì giữ hai lựa chọn B và I₈. Tác vụ đầu luôn học I₈. Chọn số bước trên lịch cố định, không chọn checkpoint bằng test. |

Ví dụ n = 128 cho K = 64, q = 8. Nếu chọn một nhánh cần cập nhật, hai pilot và lần học lại dùng tổng cộng 80 bước tối ưu LoRA. Nếu dùng lại, chỉ tốn 16 bước thử. Hai nhánh học đủ sẽ dùng 128 bước. Đây là phép đếm bước, chưa tính forward sàng lọc, khớp đầu đọc, chi phí I và R khác nhau hoặc độ trễ suy luận.

### Hai thứ tự trong repo

**O4, phát triển.** MNLI → CB → WiC → COPA → QQP → BoolQ → RTE → IMDb → Yelp → Amazon → SST-2 → DBpedia → AGNews → MultiRC → Yahoo.

**O3, kiểm tra thay đổi lịch sử.** Yelp → Amazon → MNLI → CB → COPA → QQP → RTE → IMDb → SST-2 → DBpedia → AGNews → Yahoo → MultiRC → BoolQ → WiC.

Ma trận pilot_matrix.csv liệt kê 4 cặp × 3 seed × 3 lượt rút × 10 cấu hình, tổng 360 lượt dự kiến. Các đối chứng phụ ngoài ma trận cần hạch toán riêng. Mỗi lần đánh giá chính sách chỉ sử dụng phần dữ liệu cho phép của một lượt.

Phép kiểm tra xác nhận còn dùng một hoán vị mới ghi trong cấu hình. Đánh giá theo ID tác vụ khi so các thứ tự, không gộp các vị trí khác task thành một quan sát độc lập.

## Phụ lục B. Đọc bằng chứng về hình học

Một expert có thể chỉ ra tổ hợp đặc trưng T5 đáng ưu tiên. Trên 128 cặp đầu vào không dùng nhãn, học phép chiếu từ encoder gốc tới bốn tọa độ PCA của LoRA. Dùng 128 câu khác để học bộ phân loại. Trên Yelp, T5 đạt 50,52%, dùng phép chiếu đạt 57,68% và chạy LoRA đạt 58,98%. Trên Amazon, ba mốc tương ứng là 51,30%, 52,73% và 55,34%. Phép thử này có thêm dữ liệu không nhãn nên không gộp với Bảng 3. [D7]

![Bốn chiều PCA và đóng góp ngoài encoder T5](evidence/pc_evidence.png)

*Hình 1. Phép thử riêng trên 128 nhãn, không dùng thêm support. Hàng cuối đo thay đổi NLL sau khi bỏ một PC và khớp lại bộ đọc với encoder và ba PC còn lại. Phương sai lớn và khả năng tái tạo tốt chưa đủ để kết luận chiều đó có ích.*

Trên Yelp, PC2 liên quan nhiều đến độ dài, trong khi PC3 phản ánh khoảng cách tới mức trung tính. Trên Amazon, PC2 liên quan rõ hơn với khoảng cách này. Các trục được định nghĩa theo tập câu và seed, không phải bốn ô lưu trữ cố định trong trọng số LoRA.

**Vì sao không dùng MSA để ra quyết định?** MSA so độ nhạy tương đối trên cùng các hướng thay đổi đầu vào. Một mặt phẳng và một dải cuộn thành hình trụ có thể cùng metric cục bộ dù có khả năng phân tách nhãn tuyến tính khác nhau. Trong phép thử trên hai trục tính từ và danh từ, khoảng cách cục bộ ưu tiên expert thật hơn expert xáo trong 7/8 tổ hợp. Linear CKA đạt 8/8. Khi xếp toàn bộ nguồn cũ, tương quan hạng với accuracy dùng trực tiếp là 0,57 trên Yelp và 0,16 trên Amazon, còn phụ thuộc expert đích đã học. Phép thử đó không đo G. [D7, P5]

## Phụ lục C. Nguồn và dấu vết thực nghiệm

### Hồ sơ thực nghiệm

Đường dẫn gốc tính từ thư mục sepia. Thư mục evidence kèm đề xuất chứa các bảng được dùng trong tài liệu. Các tài liệu đánh giá nội bộ chỉ cung cấp giả thuyết hoặc kiểm tra bổ sung.

| Mã | Nguồn trong dự án | Phạm vi |
|---|---|---|
| D1 | submission/sigroute_openreview_reviews.md | Quyết định, meta-review và các phản biện chính thức |
| D2 | output/gap_audit/README.md và output/acl_revision/README.md | Định tuyến, prompt gốc và kiểm tra thay đổi yêu cầu |
| D3 | output/proposal_cl/transfer4/tables.md và protocol.md | Bốn cặp O4 và thiết kế đầu đọc, kèm results.csv |
| D4 | output/proposal_cl/claude review/turn7 và turn8 | MSA, sweep 14 đích, đường học và kiểm tra ngân sách |
| D5 | evidence/robust.csv, robust_pairs.csv và check_128.zip | So cùng 128 nhãn nguồn. Mã kiểm tra và kết quả rút gọn |
| D6 | output/proposal_cl/claude review/turn4 và turn5 | Mô phỏng, rủi ro của lập luận hạng thấp |
| D7 | evidence/reconstruction.csv, inc_contrasts.csv, similarity_rank.csv và disjoint.csv | Các thí nghiệm giải thích trên biểu diễn đóng băng |

### Tài liệu nghiên cứu để đối chiếu

[P1] Hewitt và cộng sự. [Conditional Probing: Measuring Usable Information Beyond a Baseline](https://aclanthology.org/2021.emnlp-main.122/). EMNLP, 2021.

[P2] Xu và cộng sự. [A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689). ICLR, 2020.

[P3] Phối hợp module trong continual learning. [MoCL](https://aclanthology.org/2024.naacl-short.39/), NAACL 2024 và [SAPT](https://aclanthology.org/2024.acl-long.625/), ACL 2024.

[P4] Bản thảo về lựa chọn và tái sử dụng adapter được ghi trong hồ sơ. [LiteLoRA](https://arxiv.org/abs/2606.28117), [TORA](https://arxiv.org/abs/2610.01702) và [READ](https://arxiv.org/abs/2609.31600).

[P5] Cayco-Gajic và Pellegrino. [Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds](https://arxiv.org/html/2603.28764v2), mục 2 và 4. Xem thêm [Feature Kernel Distillation](https://openreview.net/forum?id=tBIQEvApZK5), ICLR 2022.

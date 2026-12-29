# Đánh giá hướng task representation cho routing

28 thg 12, 2026 · @Nguyễn Nhật Minh

Hướng này hợp logic và nhắm đúng khối cần nghiên cứu: bước chuyển hidden state thành vector đại diện cho task. Lý thuyết thì chưa đứng vững, vì nó thiếu một điều kiện đứng trước cả H1, H2 và H3: **dữ liệu train phải cho biết phần nào của input là yêu cầu**.

## Đánh giá từng mục

| Mục | Đánh giá | Lý do |
| --- | --- | --- |
| 1. Thay khối từ hidden state sang vector | Đúng | Hidden state tầng cuối đã có sẵn, không thêm lượt forward |
| 2. Mô tả hidden state | Đúng |  |
| 3.1. Input similarity khác task similarity | Đúng | Đo được, nhưng phải định nghĩa lại “task” (lỗi 4) |
| 3.2. Thông tin phân bố không đều | Chưa đủ | Không đều chưa có nghĩa là mất. Cần biết sau khi gộp, yêu cầu hay nội dung kéo mạnh hơn |
| 4, trường hợp 1 | Sai với dữ liệu CL | Covariance khuếch đại miền nội dung (lỗi 2) |
| 4, trường hợp 2 | Kết luận đúng, phản ví dụ sai | Phản ví dụ bác luôn attention pooling (lỗi 1) |
| 5. Attention pooling và prototype | Hợp lý làm baseline | Đọc được yêu cầu, nhưng kết quả phụ thuộc may rủi khi train |
| 6. Ba tính chất | Đúng là đích đến | Không học được từ dòng dữ liệu CL (lỗi 3) |
| 7. Ba mức novelty | Đúng | Mức 2 đã có người làm gần. Cơ hội nằm ở mức 3 |
| 8. H1, H2, H3 | Thiếu | Ba giả thuyết không loại trừ nhau và thiếu điều kiện về dữ liệu |

## Bốn chỗ lý thuyết phải sửa

### 1. Phản ví dụ ở mục 4 bác luôn cả attention pooling

H\_A và H\_B chứa cùng hai hàng, chỉ khác thứ tự. Attention pooling ở mục 5.2 chấm điểm từng hàng rồi cộng lại, nên nó cũng không phân biệt thứ tự. Tôi thử 10.000 vector w ngẫu nhiên và hai ma trận luôn cho cùng một kết quả.

Phản ví dụ đúng cần hai ma trận có các hàng khác nhau nhưng cùng trung bình:

```latex
H_A=\begin{bmatrix}1&0\\-1&0\end{bmatrix}\qquad H_B=\begin{bmatrix}0&1\\0&-1\end{bmatrix}
```

Mean pooling cho cả hai vector (0, 0). Attention pooling với w = (1, 0) cho (0,76, 0) và (0, 0), nên phân biệt được. Ví dụ này chỉ chứng minh pooling *có thể* làm mất thông tin. Việc đó có xảy ra trong T5 hay không vẫn phải đo.

### 2. Với dữ liệu CL, Mahalanobis trong ví dụ của mục 4 sẽ khuếch đại sai hướng

Mục 4 nói Mahalanobis giải quyết được nếu covariance chỉ đúng hướng cần giảm trọng số. Điều kiện đó không thoả khi mỗi task chỉ có một miền nội dung. Khi ấy miền không biến thiên trong task mà chỉ biến thiên giữa các task, nên covariance coi miền là dấu hiệu phân biệt tốt nhất.

Tôi mô phỏng đúng các con số của mục 4, với nhiễu 0,05:

| Dữ liệu train | Trọng số hướng task | Trọng số hướng miền | Route đúng trên A, B, C và D (topic, laptop) |
| --- | --- | --- | --- |
| Mỗi task một miền | 0,14 | 1 | 2/4, sai B và C |
| Mỗi task có cả hai miền | 1 | 0,001 | 4/4 |

Công thức và embedding giống hệt nhau, chỉ khác cách ghép dữ liệu. Vì vậy “học phép chiếu hoặc metric” ở H1 cũng thất bại nếu chỉ học từ dòng dữ liệu CL.

### 3. Ba tính chất ở mục 6 không học được từ dòng dữ liệu CL

- **Task sensitivity** cần cùng một nội dung đi với hai yêu cầu.
- **Content invariance** cần cùng một yêu cầu đi với hai nguồn nội dung.
- **Continual stability** cần extractor không đổi sau khi đã lưu prototype.

Mỗi task trong CL chỉ cho một cặp yêu cầu và nội dung, nên hai tính chất đầu không có mẫu nào để tính loss. Nếu học w chung qua các task, tính chất thứ ba bị phá. Nếu học w riêng cho từng task, lúc đó chỉ có một nhãn và cross-entropy luôn bằng 0. Dùng prototype cũ làm mẫu âm thì loss khác 0, nhưng w vẫn có thể phân biệt chỉ bằng nội dung.

### 4. Đơn vị “task” phải đổi theo

Mục 3.1 muốn mọi câu sentiment vào cùng một expert. Bank hiện tại lại có expert riêng cho IMDb, SST-2, Amazon và Yelp. Một representation bất biến với nội dung sẽ kéo IMDb gần SST-2 và MNLI gần CB. Accuracy theo task ID có thể giảm dù router tốt lên. Vì vậy hướng này phải được chấm bằng EM hoặc theo nhóm yêu cầu, không chấm bằng task ID.

## Kết quả đo H1, H2 và H3

Phép thử dùng câu mâu thuẫn: chỉ dẫn của task này ghép với nội dung của task kia. Số trong bảng là tỷ lệ câu được route theo đúng yêu cầu.

### H1 và H2: thông tin còn trong embedding gộp, ở mọi tầng

| Tầng | Mahalanobis, train câu gốc (%) | Logistic, train câu gốc (%) | Logistic, train có ghép chéo (%) |
| --- | --- | --- | --- |
| 0 | 67,8 | 60,4 | 97,1 |
| 6 | 62,2 | 42,1 | 98,3 |
| 12 | 55,3 | 36,2 | 99,6 |
| 18 | 52,5 | 31,7 | 98,8 |
| 24 | 54,4 | 30,0 | 100 |

- **H1 đúng khi yêu cầu được nói rõ.** Embedding gộp vẫn chứa yêu cầu. Tuy vậy phép chiếu đúng chỉ học được khi dữ liệu có ghép chéo.
- **H2 đúng một nửa.** Tầng càng sâu, router càng nghiêng về nội dung. Nhưng thông tin không mất ở tầng nào, và chọn tầng tốt nhất cũng chỉ lên khoảng 69%.

Hai cột logistic đo trên bốn task cảm xúc với hai lớp yêu cầu. Cột Mahalanobis đo trên cả nhóm cảm xúc và NLI với 15 task.

### H3: attention pooling đọc được yêu cầu, nhưng không ổn định

Tôi train đúng khối ở mục 5.2 bằng task ID trên cả 15 task, với ba seed, rồi route bằng prototype và cosine như mục 5.3.

| Cách gộp | Câu gốc (%) | Mâu thuẫn, từng seed (%) | Trọng số đặt vào chỉ dẫn, từng seed |
| --- | --- | --- | --- |
| Mean pooling | 97,6 đến 98,6 | 23,1; 27,8; 27,8 | 0,22 |
| Attention pooling | 99,5 đến 100 | 99,4; 100; 67,8 | 0,88; 0,96; 0,73 |

Mục 5.2 lo attention pooling khai thác shortcut mạnh hơn mean pooling. Trong ba seed này điều đó không xảy ra, nhưng khi chỉ học w trên vài task đầu thì có (phần dưới). Cách giải thích hợp lý là câu chỉ dẫn lặp lại y hệt trong mọi mẫu của một task, nên attention dễ bám vào nó.

Khi yêu cầu khó hơn, pooling mới thực sự làm yếu thông tin. Trong phép đo MAMS và WNUT của bạn (id\_ext), chỉ thu hẹp vùng pooling về chỉ dẫn đã tăng 26,1 và 17,2 điểm.

## Điều kiện còn thiếu: tín hiệu cho biết đâu là yêu cầu

Để hợp lệ với CL, tôi học w chỉ trên 2 đến 7 task đầu, đóng băng nó, rồi thêm các task sau bằng prototype. Các task dùng để kiểm tra không nằm trong nhóm dùng để học w. Mỗi hàng học w là trung bình của 20 lần chạy.

| Cách học w | Câu gốc (%) | Mâu thuẫn (%) | Thấp nhất và cao nhất | Mâu thuẫn và viết lại (%) |
| --- | --- | --- | --- | --- |
| Chỉ dùng câu gốc | 93,1 | 46,0 | 10,6 đến 98,9 | 27,2 |
| Thêm cặp đối chứng | 100 | 98,7 | 91,1 đến 100 | 69,0 |
| Không học, chỉ mã hoá dòng chỉ dẫn | 100 | 100 |  | 87,5 |

Cặp đối chứng là chỉ dẫn của một task đầu ghép với nội dung của một task đầu khác, 10 câu cho mỗi cặp. Độ phức tạp của mô hình không đổi.

Hai hàng đầu cho thấy điều quan trọng nhất về lý luận. **Cùng một kiến trúc có thể đọc yêu cầu hoặc đọc nội dung, tuỳ seed và tuỳ task nào đến trước. Cặp đối chứng làm kết quả ổn định, và cách đọc đó chuyển được sang task chưa gặp.**

Hàng cuối là lời cảnh báo. Khi chỉ dẫn tách được khỏi nội dung, baseline không cần học vẫn tốt hơn.

## Phát biểu lại hướng nghiên cứu

> **Khi mỗi task chỉ xuất hiện một lần và tách biệt, tín hiệu nào đủ để hệ thống biết phần nào của input là yêu cầu, và tín hiệu đó có chuyển sang task chưa gặp không?**

Câu hỏi ở mục 9 hỏi thông tin nằm ở đâu. Với yêu cầu nói rõ, câu trả lời là gần như ở đâu cũng còn, nên câu hỏi đó không dẫn tới method. Câu hỏi mới dẫn thẳng tới method, và nó riêng cho CL.

Chỉ nên đi tiếp thành một method khi đạt cả ba điều kiện:

1. **Thắng baseline chỉ mã hoá chỉ dẫn** trên dữ liệu tự nhiên, nơi yêu cầu nằm lẫn trong nội dung. Hội thoại là ứng viên, nhưng access\_v3 của bạn cho thấy cơ chế phức tạp trên SGD chỉ thêm 0,17 đến 0,56 điểm.
2. **Tăng EM**, không chỉ tăng tỷ lệ chọn đúng expert.
3. **Giữ được khi chỉ dẫn được viết lại.** Bản hiện tại mới đạt 69,0%, có lần chạy chỉ 25,8%.

Nếu điều kiện 1 không đạt, phần routing nên dừng ở mức phân tích, và paper nên dồn đóng góp vào mục tiêu kế thừa.

## Cách đo, giới hạn và nguồn

- **Quy mô.** Một backbone (encoder T5-Large đóng băng), 15 task Long Sequence, 64 câu train mỗi task, 360 câu mâu thuẫn và 240 câu vừa mâu thuẫn vừa viết lại.
- **Câu mâu thuẫn là câu ghép.** Chưa chứng minh chúng phổ biến trong dữ liệu tự nhiên.
- **Chưa chạy expert**, nên chưa biết route theo yêu cầu có làm câu trả lời đúng hơn không.
- **Bảng 15 task của H3 train w trên mọi task cùng lúc.** Đây là điều kiện thuận lợi hơn CL thật. Bảng học w trên vài task đầu mới hợp lệ với CL.
- **Đã có người làm gần.** [Lend Me Your Eyes](https://arxiv.org/pdf/2610.05564) dùng attention của LLM làm trọng số pooling để embedding bám câu hỏi. [Instruction Embedding](https://arxiv.org/abs/2409.19680) học biểu diễn theo task thay vì theo chủ đề. Cả hai không đặt trong CL, nên phần về tín hiệu học khi không có dữ liệu cũ có thể còn trống. Tôi chưa rà soát đủ để khẳng định.

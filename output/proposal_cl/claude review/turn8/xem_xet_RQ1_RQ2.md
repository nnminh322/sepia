# Expert cũ đóng góp gì ngoài T5: xem xét RQ1 và RQ2

29 thg 12, 2026 · @Nguyễn Nhật Minh

Ý tưởng này đáng giữ ở phần lợi ích có điều kiện U\_t, nhưng phải thu hẹp. Phép chiếu từ expert cũ giúp rõ trên nhóm cảm xúc khi ít nhãn, và phần lợi nhỏ dần tới mức không còn rõ từ 512 nhãn. Trên Amazon, đầu đọc học từ nhãn cũ mà không dùng LoRA cho kết quả tương đương.

## Kết quả kiểm lại

### Trên 14 task

Mỗi task dùng 64 câu không nhãn để học phép chiếu và 64 câu có nhãn để học đầu đọc. Nền so sánh là biểu diễn encoder và decoder của T5. Khoảng trong ngoặc là khoảng tin cậy 95%.

| Cách làm, chênh so với T5 (điểm accuracy) | 14 task | 10 task ngoài cảm xúc | 4 task cảm xúc |
| --- | --- | --- | --- |
| Thêm phép chiếu từ LoRA cũ | +1,26 \[0,20; 2,80\] | +0,21 \[−0,23; 0,70\] | +3,90 \[0,89; 7,88\] |
| Thêm phép chiếu ghép sai câu | −0,17 | −0,19 | −0,12 |
| Thêm đầu đọc học từ nhãn task cũ, không LoRA | +1,39 \[0,03; 3,47\] | +0,01 \[−0,07; 0,09\] | +4,83 \[0,67; 10,55\] |
| Thêm LoRA cũ chạy thật | +2,51 \[0,21; 5,34\] | +0,15 \[−0,17; 0,49\] | +8,41 \[2,22; 14,31\] |

### Khi số nhãn tăng

Phép chiếu học một lần trên 128 câu đích. Nền ở đây chỉ gồm encoder của T5, chấm trên 700 câu. Khoảng tin cậy chỉ tính biến động của câu test, chưa tính biến động khi chọn câu huấn luyện.

| Task và số nhãn | T5 | Thêm phép chiếu LoRA | Thêm đầu đọc nhãn cũ, không LoRA | Phép chiếu hơn T5 |
| --- | --- | --- | --- | --- |
| Yelp, 32 | 40,7 | 48,8 | 43,0 | +8,2 \[6,9; 9,4\] |
| Yelp, 128 | 50,6 | 54,6 | 51,2 | +4,0 \[2,7; 5,4\] |
| Yelp, 512 | 56,9 | 58,0 | 56,2 | +1,1 \[−0,4; 2,5\] |
| Yelp, 1.500 | 59,6 | 60,8 | 59,6 | +1,2 \[−0,4; 2,8\] |
| Amazon, 32 | 35,6 | 46,0 | 45,0 | +10,4 \[8,8; 11,9\] |
| Amazon, 128 | 45,7 | 51,2 | 50,8 | +5,5 \[4,0; 7,0\] |
| Amazon, 512 | 53,0 | 54,4 | 55,0 | +1,4 \[−0,2; 2,9\] |
| Amazon, 1.500 | 56,3 | 55,9 | 54,9 | −0,4 \[−2,0; 1,2\] |

Hai task cho hai câu trả lời khác nhau về vai trò của LoRA. Trên Yelp, nguồn là IMDb, phép chiếu LoRA hơn đầu đọc nhãn cũ 5,8 điểm ở 32 nhãn. Trên Amazon, nguồn là Yelp, hai cách gần như bằng nhau. Khi đầu đọc nhãn cũ học từ 1.500 nhãn Yelp, nó đạt 47,7 ở 32 nhãn Amazon, còn phép chiếu LoRA đạt 46,0.

Kết quả Yelp chưa đủ để ghi công cho LoRA. Đầu đọc nhãn cũ chỉ học từ 320 câu IMDb, còn expert IMDb đã học từ nhiều dữ liệu hơn.

Các giới hạn khác: checkpoint cũ, đầu đọc ridge, expert nguồn được chọn trước bằng nhãn, và tập test đã dùng trong các thử nghiệm trước.

## Từng luận điểm: giữ, sửa hay bỏ

| Luận điểm trong bài phân tích | Đánh giá | Lý do |
| --- | --- | --- |
| LoRA chủ yếu tổ chức lại thông tin đã có trong T5 | Sửa phạm vi | Đúng với những gì đo được trên nhóm cảm xúc, chưa có bằng chứng cho mọi task. Ý chung cũng đã có người nêu: [Fine-Tuning Enhances Existing Mechanisms](https://arxiv.org/abs/2402.14811) cho thấy fine-tuning tăng cường cơ chế sẵn có trên bài toán theo dõi thực thể. |
| Phần dư không dựng lại được từ T5 là đặc trưng mới | Bỏ | Phép thử chỉ dùng ánh xạ tuyến tính từ trung bình các token ở lớp cuối encoder. Dựng không được có thể do bỏ mất token, bỏ các lớp giữa, hoặc quan hệ phi tuyến. |
| R² cao nghĩa là phần đó hữu ích | Bỏ | DBpedia có R² 0,55 đến 0,79, nhưng riêng phép chiếu chỉ đạt 34,7 trong khi T5 đạt 76,7. |
| Bốn PC mang nghĩa phân cực, cường độ, độ dài | Chỉ để minh hoạ | Tên gọi do người đọc gán sau khi nhìn dữ liệu, trên hai cặp task. PC giữ phương sai lớn, không bảo đảm giữ phần giúp phân loại. |
| Phép chiếu thay được LoRA khi suy luận | Sửa | Trên Yelp thì gần đúng. Trên cả bốn task cảm xúc, chạy LoRA thật tăng 8,41 điểm còn phép chiếu tăng 3,90. |
| U\_t(C given E) = R\_t(E) − R\_t(E, C) là đại lượng cần đo | Giữ | Đây chính là phần loss giảm được trên dữ liệu ngoài mẫu khi thêm expert cũ, nên gắn thẳng với quyết định dùng lại hay không. |
| MSA giải thích hoặc chọn expert | Bỏ khỏi phương pháp | Tương quan thứ hạng 0,57 trên Yelp nhưng 0,16 trên Amazon. Phản ví dụ mặt phẳng và hình trụ cũng cho thấy MSA bằng 0 vẫn có thể đi với khả năng đọc nhãn khác nhau. |

Một điểm tôi cần sửa về phần mình: manifold nội suy giữa hai câu ngẫu nhiên mà tôi dùng trước đây kém hơn manifold tính từ và danh từ trong bài này. Manifold ngữ nghĩa phân biệt được expert thật với expert xáo nhãn ở 7 trên 8 tổ hợp. CKA làm được 8 trên 8 với chi phí thấp hơn, nên kết luận không dùng MSA vẫn giữ.

### Về lý thuyết

Phép chiếu là hàm tuyến tính của E. Vì vậy đầu đọc trên E ghép phép chiếu không biểu diễn được hàm nào mà đầu đọc trên E chưa biểu diễn được. Lợi ích chỉ có thể đến từ việc ưu tiên đúng hướng khi nhãn còn ít. Đây là một prior, và prior mờ dần khi dữ liệu tăng.

U\_t cũng phụ thuộc vào họ đầu đọc và số nhãn. C là hàm của câu đầu vào, nên nó không thêm thông tin Shannon về nhãn. Bài báo cần viết là expert giúp đọc nhãn dễ hơn với n nhãn, không viết là expert chứa thông tin mới.

## Cách phát biểu và bước tiếp theo

Nên gộp RQ1 và RQ2 thành một câu hỏi phục vụ thẳng cho continual learning:

**Với n nhãn của task mới, expert cũ giúp giảm lỗi thêm bao nhiêu so với T5 và so với việc chỉ dùng lại nhãn của task cũ?**

Câu trả lời quyết định một trong ba việc: dùng lại expert cũ, thêm residual, hoặc học LoRA độc lập. Các phân tích PC, R² và hình học chỉ nên giữ một hình giải thích, không thành đóng góp riêng. Nếu để RQ1 thành câu hỏi LoRA học gì, bài sẽ chuyển sang interpretability và phải chứng minh trên nhiều backbone và nhiều loại task.

### Thí nghiệm quyết định

Đo trên cả 14 task, với n bằng 32, 128, 512 và toàn bộ dữ liệu, dùng tập xác nhận chưa từng mở:

1. Đầu đọc trên T5.
2. T5 thêm đầu đọc học từ nhãn của task cũ, không có LoRA. Đầu này cần học trên cùng lượng nhãn nguồn như expert cũ.
3. T5 thêm phép chiếu từ expert cũ.
4. T5 thêm expert cũ chạy thật.
5. LoRA độc lập của task mới, và residual đặt trên expert cũ.

### Điều kiện dừng

- Nếu cách 2 bằng cách 4, lợi ích đến từ nhãn cũ chứ không từ LoRA. Khi đó không nên viết đóng góp là khai thác tri thức trong expert.
- Nếu ngoài nhóm cảm xúc cách 4 không hơn cách 1, phạm vi tuyên bố phải là các task cùng họ.
- Nếu residual trên expert cũ không hơn LoRA độc lập ở mức nhãn nào, giữ dùng lại và học độc lập, bỏ residual.

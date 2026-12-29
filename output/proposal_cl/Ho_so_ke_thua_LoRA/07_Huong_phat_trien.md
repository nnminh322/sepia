# 07 · Hướng phát triển và điều kiện đi tiếp

> **Trạng thái đề xuất.** Phần dưới là thiết kế cho vòng nghiên cứu sau. Chưa có kết quả xác nhận một thuật toán chọn nguồn hay quyết định cấp LoRA mới.

## 1. Câu hỏi nên đưa lên đầu bài

Với một lượng nhỏ dữ liệu gán nhãn của nhiệm vụ đang đến và một kho expert cũ không còn dữ liệu huấn luyện, **khi nào việc cập nhật biểu diễn đem lại lợi ích ngoài những gì có thể đạt được bằng cách học lại đầu ra?** Có dự báo được điều đó đủ sớm để tránh huấn luyện thử toàn bộ kho không?

Đây là hai vấn đề gắn với CL. Thứ nhất là giữ đường truy xuất của nhiệm vụ cũ khi hệ thống có thêm lựa chọn. Thứ hai là sử dụng lịch sử để giảm chi phí học nhiệm vụ mới. Đánh giá riêng từng vế, rồi kiểm tra xem mức lợi có còn sau định tuyến.

### Điều đã biết và điều còn thiếu

- Trên Amazon, expert Yelp dùng trực tiếp đã mạnh. Cải thiện so với huấn luyện độc lập có thể chỉ là thừa hưởng một hàm dự đoán có sẵn.
- Trên Yelp, trạng thái decoder của IMDb cho phép học đầu ra năm lớp tốt dù nguồn chỉ sinh Good/Bad. Đây là trường hợp nên phân biệt tín hiệu dùng lại được và quy ước đầu ra.
- Trên CB, backbone cho phép đọc tốt. Nguồn thật vượt nguồn xáo chưa đủ để chứng minh cần lịch sử.
- Trên RTE, chỉ hiệu chỉnh điểm nhãn đã cạnh tranh. Tăng quy mô bộ đọc chưa chắc đáng chi phí.
- Với DBpedia và Yahoo ở các vòng O4 trước, một LoRA MNLI duy nhất còn thiếu hụt. Dùng chúng như ứng viên tìm trường hợp cần học sâu hơn. Vì đã quan sát kết quả, phải có phép xác nhận ở dữ liệu hoặc thứ tự khác.

## 2. Nên giữ kiến trúc nào?

| Thành phần | Quyết định | Lý do và giới hạn |
|---|---|---|
| Backbone | Đóng băng trong thí nghiệm chính | Giữ đối chứng về tri thức đã có, tránh thay đổi ngầm mọi đường cũ |
| LoRA đã lưu | Bất biến. Muốn cập nhật thì tạo bản sao | Không cần replay để đảm bảo cùng hàm khi được gọi đúng. Router vẫn có thể đi sai |
| Mỗi task | Lưu định danh phép biến đổi và đầu ra riêng | Nhiều task được phép dùng cùng một LoRA hoặc chỉ backbone |
| Router lúc suy luận | Bắt đầu bằng Mahalanobis encoder tắt adapter | Chọn đúng đường trả lời. Chưa dùng khoảng cách này để kết luận nguồn nào chuyển giao tốt |
| Lựa chọn lúc học | So phần lợi của dùng lịch sử và sửa biểu diễn | Đánh giá trên mẫu chưa dùng để khớp. Tránh chọn bằng test |
| Tích hợp nhiều LoRA | Tạm hoãn | Cần chứng minh hai nguồn có ích bổ sung ngoài nguồn đơn tốt nhất và ngoài giá trị của head |

Một đường lưu cho task mới có thể là backbone + head, một LoRA cũ + head riêng hoặc LoRA mới + head. Với rank 8 ở 144 phép chiếu, một LoRA có 2.359.296 tham số. Một head tuyến tính với bias cho K lớp có 1.025 × K tham số. Với hai đến năm lớp là 2.050–5.125. So sánh này chỉ tính tham số tăng thêm. Residual head có thể cần chấm từng chuỗi nhãn, nên phải báo cả thời gian suy luận và số token. Khóa router, head và metadata vẫn tăng theo số task. Trường hợp xấu nhất vẫn có một LoRA cho mỗi task.

## 3. Phép thử quyết định, giữ cùng bộ đọc

So sánh cũ có một bất đối xứng. Nguồn đóng băng được học head chuyên biệt, còn warm start thường dự đoán qua xác suất chuỗi có sẵn của T5. Phép thử 64 + 64 giúp nhìn cơ chế nhưng cấp thêm 64 câu cho một nhánh. Cần đo lại với cùng tập nhãn, cùng ví dụ đích, cùng kiểu head và cùng giao thức khớp.

| Nhánh dự kiến | Biểu diễn khi bắt đầu | Phần được phép học | Câu hỏi |
|---|---|---|---|
| T0 | Backbone | Head | Đích đã đọc được từ mô hình gốc đến đâu? |
| T1 | Nguồn thật | Head | Lịch sử bổ sung bao nhiêu ngoài T0? |
| T2 | Bản sao nguồn thật | A, B và head | Cập nhật sâu hơn T1 có lợi không? |
| T3 | LoRA mới độc lập | A, B và head | T2 có hơn việc khởi tạo độc lập không? |
| P1, P2 | Nguồn xáo nhãn | Lần lượt giống T1, T2 | Quan hệ input–nhãn nguồn có đóng góp không? |

**Giao thức đề xuất.** Dùng linear trên h làm phép chính vì không nhận điểm nhãn sẵn có. Lặp riêng với residual head để kiểm tra độ nhạy với z. Không gộp hai bảng và không chọn biến thể tốt nhất theo test.

1. Khóa danh sách cặp, ngân sách, task xác nhận và metric trước khi xem điểm. Dùng nhiều lần rút độc lập cho **cả nguồn lẫn đích**, nhiều hoán vị cho mỗi nguồn. Giữ task đầu O4 làm trường hợp chưa có lịch sử.
2. Trên từng fold huấn luyện, khớp head cùng quy tắc cho mỗi biểu diễn ban đầu. T2 xuất phát từ bản sao của T1 và chính head đó. T3 dùng cùng quy trình khớp đầu ra ở trạng thái ban đầu. Cho từng nhánh có cập nhật cùng ngân sách và lịch lựa chọn siêu tham số. Đối chiếu thêm head chỉ học tiếp cùng số bước nếu các tối ưu khác nhau.
3. Để đánh giá giá trị **sau khi đã thay biểu diễn**, cố định từng biểu diễn cuối và khớp lại cùng kiểu head từ đầu trên cùng phần train. Chấm cả phiên bản trước và sau khi khớp lại. Lưu dự đoán ngoài fold. Câu dùng chấm không được dùng ở bất kỳ bước chọn nguồn, huấn luyện LoRA hay chọn L2 nào của fold đó.
4. Nếu phải chọn siêu tham số hoặc nguồn, dùng fold trong hoặc cấu hình khóa trước. Khi lớp quá hiếm, báo rõ phần không ước lượng được. Không dùng test để bù. Sau khi khóa lựa chọn, khớp lại trên toàn bộ support và chấm test một lần.
5. Báo chênh lệch ghép cặp theo support nguồn, support đích và seed. Báo riêng phân bố theo task, chi phí tìm kiếm, latency, bộ nhớ và số câu cần để đạt mức chất lượng định trước. NLL và accuracy có thể khác thứ hạng. Xác định metric chính từ đầu.

### Quy tắc diễn giải kết quả

| Nếu quan sát trên task xác nhận | Diễn giải và hành động |
|---|---|
| T1 thắng T0 và P1, T2 không hơn T1 | Nguồn đã cung cấp tín hiệu mà đầu ra mới khai thác được. Dùng lại nguồn và học head |
| T2 thắng T1, T3 và P2 | Có lý do nghiên cứu cơ chế cập nhật từ nguồn. Kiểm tra hiệu quả khi không biết sẵn nguồn phù hợp |
| T2 cao hơn T1 nhưng không hơn T3 | Có bằng chứng cần thích nghi biểu diễn. Chưa xác định lợi ích riêng của lịch sử đối với cập nhật |
| T0 cạnh tranh với T1, T2 và T3 | Giữ backbone + head làm baseline thực tế. Chưa có động lực cho thêm expert ở task đó |
| Không có khác biệt ổn định hoặc khoảng bất định quá rộng | Không suy ra tương đương. Tăng số lần rút nguồn và đích trước khi thêm module |

## 4. Từ đối chứng đắt đến một method đáng nghiên cứu

Việc thử mọi đường và dùng cross-validation đã là một đối chứng mạnh nhưng đắt. Chỉ sau khi phát hiện nhiều chế độ hành vi khác nhau mới đáng thiết kế cách dự đoán rẻ hơn.

**Giả thuyết ứng viên.** Một bước cập nhật LoRA từ nguồn, sau khi head đã được khớp, có cải thiện loss trên những câu khác với câu tạo gradient hay không? Nếu có, kiểm tra liệu mức cải thiện đó dự báo lợi ích cuối của T2 so với T1 tốt hơn chỉ dùng lỗi của head ban đầu. Đây là dự đoán có thể sai. Lợi ích bước đầu có thể chỉ phản ánh tốc độ học, độ hiệu chỉnh hoặc nhiễu ở fold nhỏ.

- So trên hai tập tín hiệu. Một bên chỉ dùng thông tin đã có ở đầu ra, bên còn lại thêm quan sát sau cập nhật ngắn. Dùng cùng support và ngân sách thử. Không thêm nhiều thống kê trước khi chứng minh quan sát sau cập nhật có thông tin tăng thêm.
- Với kho nhiều expert, dùng truy hồi rẻ để tạo shortlist và đánh giá riêng tỷ lệ bỏ lỡ nguồn hữu ích. Đối chứng phải gồm chọn ngẫu nhiên, nguồn gần nhất theo biểu diễn backbone, chọn bằng NLL trên support và kiểm tra toàn kho như mốc chẩn đoán. Việc duyệt toàn kho không phải lời giải cho khả năng mở rộng.
- Đo mức hụt so với lựa chọn tốt nhất trong tập ứng viên, so cả với chính sách luôn học head hoặc luôn học LoRA. Chỉ dùng điểm test của nhánh tốt nhất làm mốc sau thí nghiệm. Không cho thuật toán quyền chọn nhánh bằng điểm đó.
- Nếu lợi ích sau cập nhật ngắn không dự đoán được lợi ích cuối hoặc chi phí thử gần bằng huấn luyện đầy đủ, dừng biến thể này. Không ghép thêm heuristic để cứu điểm trung bình.

**Chưa có bằng chứng đây là novelty.** Cần phân biệt với các phương pháp chọn adapter, mở rộng theo task và học đầu ra đã có. Giá trị tiềm năng là dự báo khi nào phải sửa biểu diễn sau khi đã biết đầu ra có thể thích nghi đến đâu, với chi phí thấp hơn thử đầy đủ và không replay.

## 5. Xác nhận ở cấp continual learning

Sau phép thử cặp, chạy thật theo thứ tự O4 và ít nhất một thứ tự hoặc tập nhiệm vụ giữ riêng. Tại mỗi bước chỉ dùng backbone và các nhánh đã thực sự được cấp trước đó. Không mượn checkpoint từ một quỹ đạo khác. Tách rõ kết quả khi biết task ID và khi hệ thống tự route.

- Chấm mỗi task lúc vừa học và sau từng task tiếp theo. Báo AP cuối, mức quên, BWT, phần lỗi đi nhầm đường và trường hợp route khác nhưng đáp án vẫn đúng.
- Dùng cùng ngân sách mẫu và head khi so nguồn lịch sử với mô hình chưa có lịch sử. Báo những task bị chuyển giao âm. Tách student dùng nguồn thật, nguồn xáo và backbone.
- Đo quy mô lưu trữ tuyệt đối và theo số task, số forward/backward lúc lựa chọn và huấn luyện, thời gian, latency và tần suất cấp LoRA. Với hệ thống chia sẻ, kiểm tra hash và đầu ra cũ khi cấp đúng đường.
- Nếu muốn giữ tuyên bố về sinh văn bản, thay head K lớp bằng thích nghi đầu ra dùng chung từ vựng và thử trên tác vụ sinh tự do. Chấm EM chuẩn hóa hoặc metric sinh đúng benchmark. Không dùng danh sách nhãn đích như điều kiện ngầm.

## 6. Sửa bài ở đâu?

| Phần | Nên viết hoặc giữ | Nên hạ xuống phụ lục hoặc bỏ |
|---|---|---|
| Introduction | Hai câu hỏi về giữ quyền truy cập và kế thừa | Suy từ điểm tuyệt đối cao sang tính mới của router |
| Related work | Tách truy xuất, học biểu diễn, học head, chọn/cấp adapter và chuyển giao | Tuyên bố đầu tiên khi chưa so các phương pháp gần nhất |
| Method | Giữ cấu trúc bất biến, baseline router và định nghĩa chi phí | Trình bày warm start, phân rã NLL hoặc một head tuyến tính như đóng góp đã đủ |
| Experiments | Bốn cặp có đối chứng cùng ngân sách, cả ví dụ âm, kiểm tra cùng head và chuỗi CL thật | Lấy +69,79 ở SST-2 hoặc +1,18 O4 làm bằng chứng nhân quả duy nhất |
| Limitations | Biết tập nhãn, nguồn chỉ định, không gian task, chi phí chọn nguồn và số support | Khẳng định loại bỏ forgetting hoặc tăng trưởng bộ nhớ tuyến tính đã được giải quyết |

**Điểm dừng.** Nếu mọi task đều nghiêng về cùng một chính sách hoặc lựa chọn thích nghi không vượt được baseline đơn giản sau tính chi phí, chưa có lý do viết một thuật toán cấp LoRA mới. Khi đó nên giữ kết quả như nghiên cứu chẩn đoán có đối chứng, đồng thời đánh giá liệu phát hiện này có đủ mới và tổng quát để đứng thành một bài độc lập.

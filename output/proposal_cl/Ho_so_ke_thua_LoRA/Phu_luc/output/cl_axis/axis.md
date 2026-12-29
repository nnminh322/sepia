# Trục nghiên cứu cho SigRoute

## 1. Chọn câu hỏi

Một hệ cô lập tham số có thể giữ nguyên hàm của từng nhánh mà vẫn mất điểm khi ngân hàng task lớn lên. Nó cũng có thể nhận diện task gần hoàn hảo nhưng chưa từng dùng kỹ năng học từ quá khứ. Hai phép thử cần thiết dùng hai can thiệp khác nhau.

- **Giữ được năng lực cũ khi sử dụng thật hay không?** Với cùng tập đánh giá task cũ, chấm ngay sau lúc học và sau từng bước tiếp theo. Mỗi lần chấm cả khi ép đúng đường cũ và khi router tự chọn. Độ giảm của hệ tự chọn trừ độ giảm khi ép lại đường cũ cho biết phần suy giảm gắn với truy cập. Nếu toàn bộ đường tính, gồm head và bộ giải mã, thực sự bất biến thì số hạng thứ hai bằng 0. Sai ID từ ngày đầu là lỗi nhận diện ban đầu. Chỉ phần suy giảm theo thời gian mới đo quên. Bộ đánh giá giữ dữ liệu cũ bên ngoài learner.
- **Lịch sử đã giúp học nhanh hơn hay chưa?** Cho hai hệ cùng mẫu mới, cùng cách cập nhật, cùng số bước và cùng quyền biết task. Một hệ được dùng các nhánh quá khứ, hệ kia được dùng các biểu diễn sẵn có của backbone. So kết quả sau học ở một vài ngân sách nhỏ. Đây là lợi ích sau thích nghi có ít mẫu. Đánh giá zero-shot và so với huấn luyện LoRA riêng là hai phép khác.

Hai câu hỏi liên hệ qua quyết định lưu một đường tính để lần sau gọi lại. Có thể lưu nhiều head cùng trỏ đến một LoRA bất biến. Hai task dùng chung LoRA vẫn có thể cần hai head khác nhau. Nếu thêm task làm router chọn nhầm head, chia sẻ LoRA không tự khắc phục được lỗi này. Một nhận xét đúng về ngữ nghĩa của instruction không trả lời được câu hỏi thứ hai.

## 2. Đặc trưng có thể đo bằng ML

Với một task đích cố định, đưa cùng các đầu vào qua hai đường tính khác nhau. Ta quan tâm đến quan hệ giữa các mẫu có và khác nhãn dưới mỗi đường tính. Quan hệ ấy là thuộc tính của bộ ba **biểu diễn, nhãn đích và cách học**. Cùng một expert có thể giảm lỗi ngay lúc suy luận nhưng không giúp fit head mới, hoặc ngược lại.

Đối với riêng [head tuyến tính đã dùng](../o4_readout/train_heads.py), dữ liệu được trừ tâm theo train, chia cho độ dài RMS, thêm hệ số chặn rồi fit softmax có phạt L2. Có một kiểm tra đơn giản. Cộng cùng một vector vào mọi mẫu, xoay trực giao và nhân toàn bộ với một hằng số dương. Sau chuẩn hóa chỉ còn phép xoay. Ta xoay ngược trọng số head để thu lại cùng logits, không đổi mức phạt. Trong giới hạn tối ưu chính xác, toàn bộ họ dự đoán và phép chọn độ phạt giữ nguyên. [Kiểm tra trên Amazon seed 7](invariance.py) dịch tâm 108,53 đơn vị, đổi dấu và hoán vị trục, nhân ba độ lớn. Tất cả 192 dự đoán giữ nguyên, sai khác lớn nhất về NLL qua các fold dưới 0,000001.

Hệ quả hẹp là một dịch chuyển lớn của tâm có thể không mang giá trị gì cho head. Tích vô hướng giữa các mẫu sau chuẩn hóa, kể cả quan hệ train với test, đủ xác định dự đoán của lớp mô hình này. Không thể dùng riêng ma trận trên train để khẳng định khả năng khái quát. Các phép biến đổi thực của LoRA có thể rất khác phép xoay. Kiểm tra trên không chứng minh LoRA hoạt động bằng cách nào. Tính bất biến cũng không tự áp dụng cho LM head cố định hay cả quá trình fine-tune.

Kiểm tra thực nghiệm rẻ gồm hai bước. Đầu tiên xét độ tương đồng giữa ma trận tích vô hướng đặc trưng và ma trận cùng nhãn sau khi trừ tâm. Sau đó fit head trên một phần train, so lỗi phần train còn lại. Điểm thứ hai trực tiếp xét số mẫu, regularization và bộ học thực tế. Cả hai đều dùng nhãn đích. Không thể dùng chúng để route từng truy vấn chưa có nhãn.

## 3. Đâu là phần đã có?

| Nguồn | Tiền lệ cần tôn trọng |
|---|---|
| [Veniat et al., ICLR 2021](https://arxiv.org/abs/2012.12631) | Chọn sử dụng lại module nào và tạo module nào trong continual learning đã là một hướng nghiên cứu. |
| [LogME, ICML 2021](https://arxiv.org/abs/2102.11005) và [Cortes et al., JMLR 2012](https://www.jmlr.org/papers/v13/cortes12a.html) | Chọn nguồn qua đặc trưng đóng băng và nhãn, cũng như dùng sự tương hợp giữa các kernel, đều đã có tiền lệ. |
| [Revisiting Continual Learning in Language Models, 2026](https://arxiv.org/abs/2611.30151) | Tách năng lực của head hiện tại, head học lại và độ phân tách biểu diễn khi đo CL. Phần lớn thí nghiệm ở class-incremental. |
| [GeoRoute, §3.4](https://arxiv.org/html/2612.34486v1) | Đã dùng hình học để tìm ứng viên chia sẻ rồi kiểm tra tập nhãn và điểm trực tiếp so với backbone trên train. Họ cho phép ghi thêm phần mới vào expert chung. Đánh giá sau khi fit lại head là một câu hỏi khác. |

Vì thế thay quy tắc chọn nguồn bằng CV hoặc thay Mahalanobis bằng CKA tự nó chưa đủ cho một đóng góp. Cũng không thể quy rằng mọi router trước chỉ dựa vào từ khóa. Đối chứng hợp lý là so trực tiếp quyết định của chúng với lợi ích sau học trong cùng điều kiện.

## 4. Câu hỏi đủ rủi ro để đáng kiểm tra

**Khi nào việc học một task trước khiến nhãn của task sau học được từ ít mẫu hơn, vượt qua cả những gì đã đọc được từ backbone và tác dụng chung của việc huấn luyện thêm?**

1. Chọn vài nguồn khác nhau từ các LoRA 128 đã lưu, chỉ dùng nguồn có trước đích. Giữ cả cặp có dấu hiệu giúp và hại. Tạo đối chứng từ cùng mẫu nguồn, cùng số bước với nhãn hoán vị giữa mẫu, giữ tần suất nhãn. Đổi tên nhãn nhất quán vẫn giữ thông tin phân lớp nên không thay được đối chứng này. So thêm với một nguồn khác học nhãn thật để tách hiệu ứng huấn luyện chung. Nguồn nhãn hoán vị có thể khác độ lớn cập nhật và mức hội tụ. Ghi lại hai đại lượng đó.
2. Dùng nhiều lần rút tập hỗ trợ độc lập. So đường học tại 16, 32, 64, 128 mẫu khi lớp nào cũng quan sát được, điều chỉnh cách chia fold cho lớp hiếm. Khóa cấu hình trước khi chuyển sang nguồn, đích hoặc thứ tự mới. So với backbone chọn trong các tầng sẵn có bằng đúng train, với cùng số ứng viên hoặc báo riêng chi phí tìm kiếm. Cho cả hai phía quyền học cùng một residual LoRA nhỏ nếu cần. Mốc LoRA mới độc lập vẫn quan trọng.
3. Nếu lợi ích chỉ có ở head yếu, hạ tuyên bố về kế thừa. Nếu lợi ích chỉ xuất hiện với vài cặp, xác minh tín hiệu dự báo được các cặp đó khi đổi thứ tự. Nếu ngay cả chọn tốt nhất sau đánh giá vẫn không có lợi ích đáng kể về mẫu, điểm hay chi phí, dừng nhánh chọn expert này.
4. Nếu có tín hiệu, kiểm tra cơ chế bằng can thiệp. Tắt từng nhóm cập nhật LoRA ở encoder, decoder hoặc cross-attention trên cùng nguồn. Đo lại lợi ích với cùng readout. Chỉ dùng một phần cũ khi can thiệp phục hồi lợi ích trên đích giữ riêng. Khi đó mới có căn cứ thiết kế phương pháp tái sử dụng một phần thay vì sao chép cả expert. Tắt một phần có thể phá phối hợp giữa các lớp nên cần kiểm tra cả chiều bỏ đi và chiều chỉ giữ lại.

## 5. Điều kiện để trở lại thành một bài CL

Khóa các đường tính đã cấp cho task cũ. Khi tiếp nhận task mới, hệ chỉ được dùng nhãn và mẫu của task đó cùng trọng số đã giữ. So với nhánh không lịch sử ở cùng ngân sách. Nếu phải học phần mới, phần được lưu này phải có cơ hội giúp các task sau. So theo thời gian với giữ mãi task đầu, bỏ lịch sử, và chỉ dùng một nguồn cố định mạnh. Nếu chỉ dùng một LoRA MNLI cho cả chuỗi, kết quả dương có thể chỉ là transfer từ một nguồn tiền huấn luyện phụ.

Khi suy luận, dùng một router giữ cố định giữa các so sánh để xác định đường tính gồm nguồn và head. Thử thay cách diễn đạt giữ nguyên yêu cầu trên một tập nhỏ để kiểm tra độ bền. Đo cả số lần router sai làm mất đáp án đúng và số lần nó vô tình sửa được. Nếu không có quên do truy cập trên protocol gốc, báo đây là ràng buộc đã thỏa. Số head vẫn tăng theo task và mỗi lần kiểm tra thêm nguồn ở train tốn forward. Chưa có bằng chứng về chi phí dưới tuyến tính hay thuật toán chọn nguồn không phải duyệt kho.

## 6. Can thiệp đầu tiên trên T5

Dùng cùng LoRA cũ có cập nhật q và v ở cả encoder lẫn decoder. Trên cùng task mới, bật tắt cập nhật theo bốn cấu hình. Mỗi ô fit lại cùng loại head ở bước đầu decoder. Phiên bản chỉ bật ở decoder gồm cả cross-attention. Giữ thêm hai mốc đọc trực tiếp trung bình token encoder gốc và encoder có LoRA.

| Encoder | Decoder | Câu hỏi |
|---|---|---|
| Gốc | Gốc | Mức cơ sở tại decoder là bao nhiêu? |
| Có LoRA cũ | Gốc | Thay đổi ở encoder có giúp ngay cả khi giữ nguyên cách xử lý của decoder gốc? |
| Gốc | Có LoRA cũ | Decoder đã học có khai thác tốt hơn đúng cùng chuỗi trạng thái encoder gốc? |
| Có LoRA cũ | Có LoRA cũ | Hai phần có cần hoạt động cùng nhau? |

Chỉ so các ô ở cùng readout trước. Sau đó kiểm tra còn lợi ích khi cho phép chọn vị trí đọc trên backbone. Nếu chỉ bật decoder đã phục hồi gain, có bằng chứng rằng cập nhật encoder nguồn không cần thiết trong phép thử đó. Decoder vẫn có thể chứa thông tin đã học. Nếu cần cả hai, giữ giả thuyết tương tác giữa chúng. Một cấu hình ghép yếu có thể do hai nửa không tương thích. Cần đối chứng nhãn nguồn và nhiều tập support trước khi diễn giải là kỹ năng được kế thừa.

Nếu một phần liên tục đủ tốt, kiểm tra tái sử dụng đúng phần đó, chỉ học phần thiếu và giữ đường cũ bất biến. Nếu lịch sử không cải thiện chất lượng, số mẫu hoặc chi phí ở cùng điều kiện, không xây một bộ chọn expert phức tạp hơn cho cấu hình này.

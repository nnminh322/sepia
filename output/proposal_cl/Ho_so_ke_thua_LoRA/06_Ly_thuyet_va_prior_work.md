# 06 · Cơ sở lý thuyết và phạm vi tính mới

## Một định nghĩa kiểm chứng được

Giả sử trong T5 đã có một tín hiệu giúp phân biệt đánh giá tốt và xấu. Sau khi học Yelp, T5 thay đổi cách đưa tín hiệu đó tới đầu ra. Có ba khả năng trên Amazon.

1. **Chạy ngay được.** Ngay cả khi chưa cập nhật trên Amazon, thứ tự xác suất các nhãn đã đúng. Trường hợp này vẫn có thể cần đổi ngưỡng giữa “positive” và “very positive”.
2. **Đọc ra được với ít nhãn.** Đầu ra cũ chưa phù hợp nhưng một hàm tuyến tính đơn giản học trên Amazon sử dụng được trạng thái mạng khi bật Yelp. Hai tập có thể cùng chia sẻ trục cảm xúc trong khi quy ước chia mức khác nhau.
3. **Học tiếp có lợi.** Sau khi đã cho phép một bộ đọc mạnh, việc thay đổi chính LoRA vẫn cải thiện dự đoán trên dữ liệu đích chưa nhìn thấy. Cần tách lợi ích đó khỏi lợi ích có sẵn trước huấn luyện.

Đây là ba phép đo, có thể cùng đúng hoặc chỉ đúng một phần. Nói “tri thức” trong phạm vi thí nghiệm này là nói về **mức giảm lỗi trên dữ liệu mới nhờ liên kết input–nhãn đã học ở nguồn, dưới một cách sử dụng và ngân sách nhãn đích xác định**. Phải chỉ rõ mô hình so sánh. Không thể từ phép đo này suy ra T5 ban đầu hoàn toàn thiếu khái niệm cảm xúc hay quan hệ kéo theo. LoRA là một can thiệp vào hàm của backbone. Khả năng dùng lại được đo trên hàm đã can thiệp.

## Tại sao cùng họ chưa đủ?

Một cách nhìn kinh tế là tách mô hình thành biểu diễn h(x) và cách đọc phụ thuộc task. Nếu h đã bảo toàn đặc trưng đích và biên quyết định đích đơn giản trong h, ta chỉ phải ước lượng cách đọc. Nếu h làm mất phân biệt cần thiết hoặc bộ đọc bị giới hạn, việc cập nhật sâu hơn có thể giảm sai số xấp xỉ. Đổi lại, với 16–128 câu, nghiệm cập nhật có thể nhạy với mẫu và siêu tham số. Đây là giả thuyết về sai số xấp xỉ và sai số ước lượng. Số tham số tự nó không chứng minh hiện tượng quá khớp.

Trong lý thuyết biểu diễn chung, lợi ích ít mẫu cần các task huấn luyện đủ đa dạng để xác định biểu diễn dùng được về sau. [Tripuraneni, Jordan và Jin](https://arxiv.org/abs/2006.11650) phát biểu kết quả dưới các điều kiện về sự đa dạng và họ hàm. [Bản tuyến tính](https://arxiv.org/abs/2002.11684) làm rõ trường hợp nhiều task cùng phụ thuộc một không gian con. Một nguồn IMDb nhị phân **không đủ nhận dạng** mọi chiều để phân biệt năm mức Yelp. Ví dụ, hai biểu diễn đều dự đoán đúng dấu cảm xúc trên IMDb. Một biểu diễn chỉ giữ dấu, biểu diễn kia giữ cả cường độ. Dữ liệu nhị phân không buộc hai nghiệm phải khác nhau về loss. Khả năng đọc cường độ trên Yelp có thể nhờ cấu trúc đã có trong T5.

Trong NLP, [Vu và cộng sự](https://aclanthology.org/2020.emnlp-main.635/) quan sát cả chuyển giao giữa những nhiệm vụ khác loại, còn [Pruksachatkun và cộng sự](https://aclanthology.org/2020.acl-main.467/) cho thấy khó quy lợi ích cho một kỹ năng nhỏ từ probe. Cùng nhãn, cùng miền và cùng phép suy luận là ba yếu tố khác nhau. Bốn cặp O4 không tạo thiết kế trực giao để định lượng riêng từng yếu tố.

## Tại sao đối chứng xáo nhãn vẫn có thể rất mạnh hoặc rất yếu?

Xáo trả lời giữa mẫu giữ phân bố nhãn và bộ input. Nguồn vẫn có thể học sinh câu hợp lệ, thay đổi độ tự tin, điều hướng biểu diễn tới một miền hoặc làm hỏng khả năng có sẵn. Thêm nữa, một hoán vị hữu hạn có thể còn tương quan tình cờ. Trong thị giác, [Maennel và cộng sự](https://arxiv.org/abs/2006.10455) đã quan sát huấn luyện nhãn ngẫu nhiên giúp tối ưu task sau. Đây là tiền lệ, không xác nhận cùng cơ chế trên T5. Trong LLM, [nghiên cứu về định dạng và độ tương đồng gradient](https://arxiv.org/abs/2609.19589) cũng khuyến cáo thận trọng khi dùng gradient cosine suy ra kỹ năng. Kiểm tra ở đây phải dùng cả backbone lẫn nguồn hoán vị.

Có thể tách đúng theo đại số trên cùng tập test. Lợi thế của nguồn thật so với backbone bằng lợi thế của thật so với hoán vị cộng lợi thế của hoán vị so với backbone. Vế thứ hai gồm nhiều cơ chế. Gọi nó là regularization thuần túy sẽ vượt bằng chứng. Tương tự, một kết quả tốt hơn khi buộc chọn vẫn có thể đến từ prior nhãn, ngưỡng phân lớp hoặc độ dài chuỗi.

## Tại sao khởi tạo cả BA không bảo đảm kế thừa?

Giữ nguyên tích BA khi thay B bằng BQ và A bằng Q⁻¹A với Q khả nghịch. Hàm tại bước 0 không đổi về toán học. Tuy nhiên Adam trên hai thừa số có thể đi theo quỹ đạo khác. [LoRA Done RITE](https://arxiv.org/abs/2410.20625) nghiên cứu đúng vấn đề bất biến này. Ở đây chép A và B gốc, rồi đặt lại Adam. Thử nghiệm đánh giá **thủ tục chép hai thừa số trong cấu hình đã khóa**, chưa tách được tác dụng của hàm ban đầu khỏi hình học tối ưu. Không nên giải thích chênh lệch của warm start bằng tri thức lưu trong riêng một thừa số.

Một nguyên nhân có thể kiểm tra là việc học lại quy ước trả lời cùng lúc với thay đổi biểu diễn có thể làm giảm tín hiệu sẵn có. [Kumar và cộng sự](https://arxiv.org/abs/2202.10054) phân tích méo đặc trưng trong thiết lập OOD và mô hình tuyến tính. T5 ở đây đánh giá trong phân phối đích, nên không thể viện kết quả đó làm định lý cho thí nghiệm này.

**Một ví dụ tuyến tính.** Giả sử cập nhật chỉ xoay tọa độ của h. Khi ấy một vector phân lớp quay theo cùng phép xoay giữ nguyên mọi tích vô hướng với h, nhưng dùng nguyên vector cũ có thể cho dự đoán sai. Trái lại, nếu hai vùng h mang nhãn khác nhau bị ép vào đúng một điểm thì mọi hàm chỉ quan sát h đều phải sai ở một phần của hai vùng. Dữ liệu cho phép đo độ hồi phục của bộ đọc tuyến tính. Nó không chứng minh mạng đã xoay h hoặc làm trùng hai vùng. Các thao tác đổi tỷ lệ, đổi bias, nhiễu và sai số ước lượng ở 64 mẫu cũng có thể cho kết quả tương tự.

So sánh linear probe trước và sau có tiền lệ trong [Davari và cộng sự](https://arxiv.org/abs/2203.13381). [Backward Feature Projection](https://arxiv.org/abs/2303.14595) cho phép thay đổi biểu diễn qua ánh xạ tuyến tính trong bài toán bảo toàn phân tách lớp cũ. [SEQ*](https://aclanthology.org/2024.acl-long.794/) cũng nhấn mạnh giá trị của baseline đơn giản cho NLP. Điểm cần giữ ở đây là đang đo khả năng đọc **nhãn đích** trên một bản sao được phép cập nhật, đồng thời giữ nguyên expert gốc. Đây là câu hỏi về forward transfer. Không gọi phần giảm trên bản sao là catastrophic forgetting của expert nguồn.

## Giới hạn novelty và quyết định kiến trúc

[MoCL](https://aclanthology.org/2024.naacl-short.39/) và [SAPT](https://aclanthology.org/2024.acl-long.625/) đã nghiên cứu tương tác giữa mô-đun cũ với task mới. [SAFM](https://aclanthology.org/2026.eacl-long.37/) nghiên cứu dùng lại và phối hợp adapter. [LoDA](https://proceedings.mlr.press/v306/he26f.html) khai thác các hướng chia sẻ và riêng. Gần hơn, [LiteLoRA](https://arxiv.org/abs/2606.28117) đã học quyết định tái sử dụng hay cấp adapter, [TORA](https://arxiv.org/abs/2610.01702) chọn chuyển giao hay tách riêng qua hình học và [READ](https://arxiv.org/abs/2609.31600) đề xuất ghép nối một chiều. Ba bài cuối là bản thảo arXiv ở các đường dẫn trên. “Có cơ chế tích hợp”, “tự chọn expert” hoặc “giữ đông LoRA cũ” đều chưa tự tạo đóng góp.

**Câu hỏi nghiên cứu có thể kiểm chứng** là liệu trên dữ liệu task mới, lợi ích của việc sửa biểu diễn so với cách đọc tốt nhất từ các đường đóng băng có thể được ước lượng đủ tin cậy để quyết định cấp tham số mà không replay. Đường cơ sở nghiêm túc là CV chọn giữa backbone + head, nguồn cũ + head và LoRA độc lập. Với ít mẫu, kết quả CV cũng nhiễu. Phải so trực tiếp với quy tắc đơn giản này, không dùng một ngưỡng giống nhau đặt bằng test. Một phương pháp đắt ngang học thử mọi nhánh rồi mới chọn chỉ là baseline nghiên cứu. Cần báo chi phí tìm nguồn, số lần forward, số tham số bổ sung và sai số do chọn nhầm. Điểm cao của nguồn được chỉ định thủ công chưa giải quyết truy hồi từ pool.

**Giới hạn phạm vi.** Trên bài sinh tự do, một head hữu hạn thay đổi không gian đầu ra. Kết quả này trực tiếp hỗ trợ phân loại có nhãn biết trước. Muốn giữ tuyên bố generative CL, kiểm tra riêng một cách thích nghi đầu ra bảo toàn sinh tự do, chẳng hạn một biến đổi nhỏ trên trạng thái decoder với ma trận từ vựng giữ nguyên, dưới cùng ngân sách và metric sinh. Chưa có bằng chứng rằng cách đó đạt kết quả của head phân loại.

## Mỗi công cụ trả lời được câu hỏi nào?

| Công cụ | Đo được gì? | Chưa đủ để khẳng định |
|---|---|---|
| SVD, góc chính và phổ của BA | Thành phần cập nhật có lặp lại qua seed hay không | Một hướng có ý nghĩa ngữ nghĩa cố định |
| Gradient hoặc can thiệp tắt/bật LoRA | Độ nhạy cục bộ hoặc mức cần thiết trong một ngữ cảnh | Expert nào luôn truyền tri thức tốt nhất |
| Forced và NLL có điều kiện | Khả năng xếp đúng chuỗi nhãn nếu biết bộ đáp án | Năng lực sinh tự do hay hiểu nội dung độc lập với prompt |
| Linear probe trên h | Một lớp tuyến tính học với n ví dụ có đọc được nhãn không | Vị trí duy nhất lưu tri thức hoặc việc thông tin đã biến mất |
| Đổi riêng h hay z khi học head | Mức phụ thuộc của thuật toán đọc vào từng kênh | Phân rã nhân quả độc lập hoặc phần trăm thông tin trong từng tầng |
| Can thiệp trước và sau cập nhật trên bộ rời | Bộ đọc cũ còn dùng được và khớp lại có phục hồi không | Forgetting của expert đã đóng băng trên các task cũ |

### Liên hệ với nghiên cứu trước

Đối với mô hình cô lập, [EPI](https://aclanthology.org/2023.acl-long.612/) là mốc cho câu chuyện giữ tham số và truy xuất. Đối với hình học, [ghi chú MSA](Phu_luc/output/acl_revision/reading.md) phân biệt biến đổi cục bộ của hai hàm trên cùng đầu vào với độ phân tán các câu của một task. Hai đại lượng có thể liên hệ, nhưng phép so Jacobian đắt hơn và chưa được chứng minh có giá trị dự báo chuyển giao trong các thí nghiệm trên. [Tổng hợp prior work về cô lập](Phu_luc/output/isolation_prior_work/README.md) giữ các hướng liên quan và phạm vi đối chiếu.

**Giới hạn của hồ sơ.** Đây là tổng hợp tài liệu đã đọc trong dự án. Các kết luận về khoảng trống cần được đối chiếu lại trước khi nộp. Các kết quả cao trên bốn cặp không phải bằng chứng về tính mới của thuật toán. Xem [phản biện đề xuất cũ](Phu_luc/output/proposal_cl/ACL_review.md) trước khi sử dụng lại bộ nhớ hướng gradient.

# Kế thừa cái gì khi một LoRA cũ giúp task mới?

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

## Bằng chứng có thể đọc được ở đâu?

Trong lần chạy này, h là vector 1.024 chiều tại vị trí mở đầu của decoder sau khi đã nhìn encoder. z là vector log xác suất của tất cả câu trả lời hợp lệ, gồm cả EOS. z dùng nhiều bước decoder. Head residual dự đoán bằng z + Wh + b. Vì vậy **head thắng chưa chứng minh tín hiệu đến từ h**. Có thể chỉ cần hiệu chỉnh z. Đối chứng linear bỏ z, còn scores chỉ xử lý z. Các kết quả cụ thể nằm trong [bảng 2](tables.md).

Một phép can thiệp rẻ hơn phân tích từng tầng là thay riêng h và z ở đầu vào head rồi học lại W, b trên cùng fold. Đặt T là backbone, S là nguồn thật. Phép thử sau được thêm sau khi xem điểm head. Sai số do seed và test vẫn còn. Mỗi ô là accuracy trung bình ở N = 128 trên tập test đầy đủ, đơn vị %.

| Cặp | hT, zT | hS, zT | hT, zS | hS, zS |
|---|---:|---:|---:|---:|
| Yelp → Amazon | 35,29 | 50,65 | 56,51 | 59,64 |
| MNLI → RTE | 77,34 | 80,86 | 83,59 | 83,33 |
| MNLI → CB | 93,75 | 91,52 | 90,62 | 92,86 |
| IMDb → Yelp | 24,09 | 52,60 | 47,79 | 60,29 |

Nguồn hoán vị P là đối chứng gần hơn về input và tần suất đáp án. [Tất cả lượt chạy](cross.csv) dùng đúng cùng quy tắc chọn L2 với head chính, các ô đường chéo được kiểm tra khớp từng dự đoán.

| Cặp | hP, zP | hS, zP | hP, zS | hS, zS |
|---|---:|---:|---:|---:|
| Yelp → Amazon | 35,94 | 53,12 | 55,73 | 59,64 |
| MNLI → RTE | 69,92 | 84,51 | 84,24 | 83,33 |
| MNLI → CB | 78,57 | 91,96 | 86,16 | 92,86 |
| IMDb → Yelp | 51,95 | 60,03 | 56,64 | 60,29 |

- **Amazon** có tín hiệu ở cả hai đường. Giữ z của nguồn thật, đổi h từ T5 sang nguồn thật chỉ thêm 3,13 điểm. Giữ z của T5, cùng thay đổi đó thêm 15,36 điểm. Hai kênh mang thông tin trùng nhau, không cộng hai hiệu để báo phần trăm đóng góp.
- **RTE** có thể lấy phần lớn lợi ích bằng điểm nhãn của MNLI. Điểm cao hơn 0,26 khi dùng hT cùng zS so với hS cùng zS không đủ chứng minh ưu thế. So cả linear với linear trên backbone để tránh phóng đại lợi ích do chênh hiệu chỉnh z.
- **CB** là phản ví dụ cho quy tắc “hơn shuffle tức là nguồn có ích”. Với head, nguồn đúng hơn shuffle 14,29 điểm, nhưng thấp hơn T5 0,89 điểm. Tập CB chỉ 56 câu. Khoảng cách 0,89 bằng nửa câu đúng trung bình mỗi lượt.
- **Yelp** cho thấy vai trò của trạng thái decoder khi đổi bộ nhãn. Giữ z của IMDb hoán vị và thay riêng h bằng IMDb thật đạt 60,03, rất gần 60,29 khi cả hai từ IMDb thật. Nhưng ngay IMDb hoán vị cũng tăng mạnh so với backbone. Không được quy toàn bộ phần tăng đó cho nhãn thật.

Hai can thiệp này đo nơi có thể *đọc* tín hiệu ở đầu ra. Chúng không định vị nơi tạo ra nó trong 144 phép chiếu q/v. h và z phụ thuộc cùng một mạng và mức logit thay đổi có thể làm thay đổi độ khó của hồi quy residual. Không dùng kết quả để tuyên bố tri thức nằm trong decoder, A hay B.

## Tại sao đối chứng xáo nhãn vẫn có thể rất mạnh hoặc rất yếu?

Xáo trả lời giữa mẫu giữ phân bố nhãn và bộ input. Nguồn vẫn có thể học sinh câu hợp lệ, thay đổi độ tự tin, điều hướng biểu diễn tới một miền hoặc làm hỏng khả năng có sẵn. Thêm nữa, một hoán vị hữu hạn có thể còn tương quan tình cờ. Trong thị giác, [Maennel và cộng sự](https://arxiv.org/abs/2006.10455) đã quan sát huấn luyện nhãn ngẫu nhiên giúp tối ưu task sau. Đây là tiền lệ, không xác nhận cùng cơ chế trên T5. Trong LLM, [nghiên cứu về định dạng và độ tương đồng gradient](https://arxiv.org/abs/2609.19589) cũng khuyến cáo thận trọng khi dùng gradient cosine suy ra kỹ năng. Kiểm tra ở đây phải dùng cả backbone lẫn nguồn hoán vị.

Có thể tách đúng theo đại số trên cùng tập test. Lợi thế của nguồn thật so với backbone bằng lợi thế của thật so với hoán vị cộng lợi thế của hoán vị so với backbone. Vế thứ hai gồm nhiều cơ chế. Gọi nó là regularization thuần túy sẽ vượt bằng chứng. Tương tự, một kết quả tốt hơn khi buộc chọn vẫn có thể đến từ prior nhãn, ngưỡng phân lớp hoặc độ dài chuỗi.

## Tại sao khởi tạo cả BA không bảo đảm kế thừa?

Giữ nguyên tích BA khi thay B bằng BQ và A bằng Q⁻¹A với Q khả nghịch. Hàm tại bước 0 không đổi về toán học. Tuy nhiên Adam trên hai thừa số có thể đi theo quỹ đạo khác. [LoRA Done RITE](https://arxiv.org/abs/2410.20625) nghiên cứu đúng vấn đề bất biến này. Ở đây chép A và B gốc, rồi đặt lại Adam. Thử nghiệm đánh giá **thủ tục chép hai thừa số trong cấu hình đã khóa**, chưa tách được tác dụng của hàm ban đầu khỏi hình học tối ưu. Không nên giải thích chênh lệch của warm start bằng tri thức lưu trong riêng một thừa số.

Một nguyên nhân có thể kiểm tra là việc học lại quy ước trả lời cùng lúc với thay đổi biểu diễn có thể làm giảm tín hiệu sẵn có. [Kumar và cộng sự](https://arxiv.org/abs/2202.10054) phân tích méo đặc trưng trong thiết lập OOD và mô hình tuyến tính. T5 ở đây đánh giá trong phân phối đích, nên không thể viện kết quả đó làm định lý cho thí nghiệm này. [Phép thử 64 + 64](probe.md) dùng 64 câu đầu cập nhật bản sao LoRA, và chỉ dùng 64 câu cuối để khớp bộ đọc. Cùng các câu sau, cùng seed chia fold, cùng thuật toán và cùng dữ liệu test. Ba phép đo cùng dùng h ở vị trí đầu decoder. Chúng trả lời liệu bộ đọc cũ còn hoạt động sau bước cập nhật và liệu một bộ đọc mới vẫn truy cập được tín hiệu đó hay không.

**IMDb → Yelp.** Trước khi học Yelp, linear đạt 57,29. Áp nguyên head đó sau 16 bước LoRA chỉ còn 32,68. Học lại bộ đọc trên cùng 64 câu cuối đưa kết quả lên 51,69. Cả bốn tổ hợp đều hồi phục một phần. Khoảng cách còn lại −5,60 điểm, khoảng theo câu [−9,77 đến −1,30]. Chỉ một tổ hợp có head mới vượt trước. Khả năng dùng lại bộ đọc và độ dễ học một bộ đọc mới là hai tính chất phân biệt được.

**Yelp → Amazon.** Head cũ giảm 5,21 điểm, nhưng head khớp lại chênh +1,04 so với trước cập nhật với khoảng [−1,69 đến +3,78]. Trong cùng phép thử này, điểm forced của mô hình không head lại giảm 8,20. Chỉ định vị thất bại bằng điểm đầu ra sẽ đưa ra kết luận quá mạnh. Trên RTE, linear khớp lại thay đổi −1,69 và CB +1,79, cả hai khoảng theo câu đều chứa 0.

**Một ví dụ tuyến tính.** Giả sử cập nhật chỉ xoay tọa độ của h. Khi ấy một vector phân lớp quay theo cùng phép xoay giữ nguyên mọi tích vô hướng với h, nhưng dùng nguyên vector cũ có thể cho dự đoán sai. Trái lại, nếu hai vùng h mang nhãn khác nhau bị ép vào đúng một điểm thì mọi hàm chỉ quan sát h đều phải sai ở một phần của hai vùng. Dữ liệu cho phép đo độ hồi phục của bộ đọc tuyến tính. Nó không chứng minh mạng đã xoay h hoặc làm trùng hai vùng. Các thao tác đổi tỷ lệ, đổi bias, nhiễu và sai số ước lượng ở 64 mẫu cũng có thể cho kết quả tương tự.

So sánh linear probe trước và sau có tiền lệ trong [Davari và cộng sự](https://arxiv.org/abs/2203.13381). [Backward Feature Projection](https://arxiv.org/abs/2303.14595) cho phép thay đổi biểu diễn qua ánh xạ tuyến tính trong bài toán bảo toàn phân tách lớp cũ. [SEQ*](https://aclanthology.org/2024.acl-long.794/) cũng nhấn mạnh giá trị của baseline đơn giản cho NLP. Điểm cần giữ ở đây là đang đo khả năng đọc **nhãn đích** trên một bản sao được phép cập nhật, đồng thời giữ nguyên expert gốc. Đây là câu hỏi về forward transfer. Không gọi phần giảm trên bản sao là catastrophic forgetting của expert nguồn.

## Giới hạn novelty và quyết định kiến trúc

[MoCL](https://aclanthology.org/2024.naacl-short.39/) và [SAPT](https://aclanthology.org/2024.acl-long.625/) đã nghiên cứu tương tác giữa mô-đun cũ với task mới. [SAFM](https://aclanthology.org/2026.eacl-long.37/) nghiên cứu dùng lại và phối hợp adapter. [LoDA](https://proceedings.mlr.press/v306/he26f.html) khai thác các hướng chia sẻ và riêng. Gần hơn, [LiteLoRA](https://arxiv.org/abs/2606.28117) đã học quyết định tái sử dụng hay cấp adapter, [TORA](https://arxiv.org/abs/2610.01702) chọn chuyển giao hay tách riêng qua hình học và [READ](https://arxiv.org/abs/2609.31600) đề xuất ghép nối một chiều. Ba bài cuối là bản thảo arXiv ở các đường dẫn trên. “Có cơ chế tích hợp”, “tự chọn expert” hoặc “giữ đông LoRA cũ” đều chưa tự tạo đóng góp.

**Nên bảo toàn tính cô lập của đường suy luận đã lưu.** Mỗi task có thể lưu tham chiếu đến một biến đổi đóng băng và cách đọc riêng. Nếu phù hợp, nhiều task dùng cùng một biến đổi, hoặc dùng thẳng backbone. Chỉ mở LoRA mới khi thay đổi biểu diễn có giá trị dự đoán tăng thêm trên dữ liệu chưa dùng để khớp. Adapter cũ và head cũ bất biến thì hàm cũ được giữ với điều kiện route đúng. Số head và khóa định tuyến vẫn tăng theo task, và trường hợp xấu nhất vẫn cần mỗi task một LoRA.

**Câu hỏi nghiên cứu có thể kiểm chứng** là liệu trên dữ liệu task mới, lợi ích của việc sửa biểu diễn so với cách đọc tốt nhất từ các đường đóng băng có thể được ước lượng đủ tin cậy để quyết định cấp tham số mà không replay. Đường cơ sở nghiêm túc là CV chọn giữa backbone + head, nguồn cũ + head và LoRA độc lập. Với ít mẫu, kết quả CV cũng nhiễu. Phải so trực tiếp với quy tắc đơn giản này, không dùng một ngưỡng giống nhau đặt bằng test. Một phương pháp đắt ngang học thử mọi nhánh rồi mới chọn chỉ là baseline nghiên cứu. Cần báo chi phí tìm nguồn, số lần forward, số tham số bổ sung và sai số do chọn nhầm. Điểm cao của nguồn được chỉ định thủ công chưa giải quyết truy hồi từ pool.

**Giới hạn phạm vi.** Trên bài sinh tự do, một head hữu hạn thay đổi không gian đầu ra. Kết quả này trực tiếp hỗ trợ phân loại có nhãn biết trước. Muốn giữ tuyên bố generative CL, kiểm tra riêng một cách thích nghi đầu ra bảo toàn sinh tự do, chẳng hạn một biến đổi nhỏ trên trạng thái decoder với ma trận từ vựng giữ nguyên, dưới cùng ngân sách và metric sinh. Chưa có bằng chứng rằng cách đó đạt kết quả của head phân loại.

## Thí nghiệm có thể thay đổi quyết định tiếp theo

So sánh trực tiếp hai đường học cùng một đầu ra. Đường thứ nhất giữ nguyên expert được chọn và chỉ học head đích. Đường thứ hai bắt đầu với chính head đó rồi cho phép cập nhật bản sao A, B. Giữ lại cả đối chứng LoRA độc lập kèm cùng kiểu head. Mọi dự đoán dùng để ra quyết định phải đến từ fold chưa dùng để học cả head lẫn LoRA. Chọn siêu tham số bên trong fold huấn luyện hoặc định trước. Đánh giá cuối trên test chưa dùng để chọn. Đây là cách đo phần giá trị tăng thêm của sửa biểu diễn sau khi đã cho phép đổi cách đọc, khắc phục sự bất đối xứng giữa LoRA sinh nhãn và head phân loại trong bảng chính.

Nếu sai số ngoài fold của nhánh cập nhật không thấp hơn, giữ tham chiếu đến expert cũ và lưu head. Nếu có ưu thế lặp lại, so việc cấp một LoRA mới với sao chép nguồn, rồi mới nghiên cứu một tiêu chí rẻ dự báo quyết định đó. Phải có ít nhất một tình huống cần cập nhật và một tình huống chỉ cần đọc, nếu không quy tắc cố định có thể đã đủ. Cần kiểm tra trên nguồn được chọn tự động và cặp chưa dùng để xây dựng giả thuyết. Không gọi bản thân quy trình này là novelty. Nó là phép thử xem có tồn tại bài toán lựa chọn đáng nghiên cứu hay không.

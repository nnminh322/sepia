# Router cần nhận ra yêu cầu nào, và lấy bằng chứng từ đâu?

[Đối chiếu prior work](reading.md) · [Năm phép thử và giới hạn](results.md) · [Đối chứng trên hai LoRA thật](field_scores.csv) · [Kiểm tra lại](validate.py)

**Kết luận.** Hướng nghiên cứu đáng theo đuổi nếu trọng tâm là xác định phép phán đoán đang được yêu cầu khi các dấu hiệu bề mặt không còn trùng với nhiệm vụ. Một hệ có thể nhận ra cả hai khái niệm xuất hiện trong câu nhưng gán nhầm khái niệm nào cần kiểm tra. Một hệ khác đọc được từng khái niệm nhưng kết hợp sai. Hai lỗi này có dự đoán thực nghiệm khác nhau và cần các đối chứng khác nhau.

Phạm vi là chọn một trong các nhánh cô lập đã có, trước khi sinh đáp án. Không xét kế thừa tri thức. Những phần “đã đo” dưới đây chỉ áp dụng cho T5-Large và các pilot tại chỗ. Các phép thử lấy cảm hứng từ ngôn ngữ học, interpretability và retrieval chỉ giúp xây dựng giả thuyết.

## Câu 1. Thông tin nào thật sự quyết định task?

### Một định nghĩa có thể kiểm nghiệm

Với chỉ dẫn và đầu vào cho trước, hãy xác định **bằng chứng nào sẽ khiến người chấm chấp nhận một câu trả lời**. Đối với phân loại, đó là quy tắc ánh xạ từ nội dung sang nhãn ngữ nghĩa, cùng quy ước xuất nhãn nếu các expert không tự đổi mã được. Đối với sinh mở, dùng điều kiện chấp nhận câu trả lời thay vì đòi một chuỗi chuẩn duy nhất.

Hai yêu cầu có thể coi là tương đương về thao tác trong một phạm vi nếu chúng đòi cùng quyết định trên mọi nội dung thích hợp trong phạm vi đó, sau khi giải mã các nhãn. Một tập nội dung hữu hạn có thể **bác bỏ** tương đương chỉ với một phản ví dụ. Đồng ý trên tập hữu hạn chưa chứng minh tương đương ở mọi nơi. Đây là lý do cần thiết kế những ví dụ mà hai yêu cầu hợp lý cho ra kết quả khác nhau.

| Đối tượng | Ví dụ tối thiểu | Dự đoán hợp lý về routing |
|---|---|---|
| Phép phán đoán | Hai câu có tương đương không? Câu đầu có kéo theo câu sau không? | Cần phân biệt khi một chiều suy ra đúng nhưng chiều còn lại sai. Cả hai câu hỏi đều dùng Yes/No. |
| Vai trò của từng đối số | A kéo theo B hay B kéo theo A? | Thay đổi thứ tự có thể làm đổi nghĩa dù tập token giống hệt. Nếu một expert làm được cả hai chiều, ID không bắt buộc phải đổi. |
| Tiêu chí nào đang có hiệu lực | Kiểm tra X, bỏ qua Y hay kiểm tra Y, bỏ qua X? | Cùng hai từ chỉ nhiệm vụ. Cần gắn đúng vai trò cho từng cụm. |
| Phạm vi tác động và tổ hợp | Bắt buộc đúng hay không thể sai? Bắt buộc sai hay không thể đúng? | Trong logic hai trị, hai câu cùng nhóm cho một tiêu chí. Chỉ nhìn chữ “đúng” và “sai” sẽ chia sai nhóm. |
| Quy ước của câu trả lời | Yes/No với nghĩa đã chốt rồi đổi thành A/B | Giữ phán đoán, thay mã. Chỉ coi đổi nguồn là cần thiết nếu đường cũ không thực hiện được quy ước. |
| Miền chuyên môn có liên quan | Câu hỏi y khoa và câu hỏi đời sống có cùng dạng ngữ pháp | Miền có thể quyết định năng lực cần dùng. Chỉ yêu cầu bất biến với thay đổi đã xác minh không làm đổi yêu cầu hay lợi thế của expert. |

Ví dụ, “Hà nuôi một con mèo” kéo theo “Hà nuôi một con vật”. Chiều ngược lại không đúng trong mọi hoàn cảnh. Một câu hỏi tương đương, một câu hỏi kéo theo, một câu hỏi mâu thuẫn có thể luôn cùng xuất hiện với dạng văn bản “hai câu”. Phân biệt cần dựa vào quan hệ được hỏi.

### Cái gì đã có bằng chứng, cái gì còn là giả thuyết?

1. **Có thể chứng minh mất thông tin.** Với lookup không vị trí cộng hoặc lấy trung bình, mọi hoán vị của cùng multiset token cho cùng vector. Hai task cân bằng khác nhãn route trên từng cặp như vậy buộc mọi ánh xạ chỉ nhìn vector đó đạt tối đa 50% đúng ID kỳ vọng. GMM, MLP, kernel hay đo khoảng cách trên đa tạp từ chính vector đó đều chịu giới hạn. Điều này chạm trực tiếp cơ chế router của [Latent-LoRA](https://aclanthology.org/2026.findings-emnlp.1390/) khi giả định đầu vào thỏa, không chặn EM của cả hệ.
2. **Có thể chỉ ra truy xuất kém trong một điều kiện.** [Hai LoRA thật](results.md) cho thấy SigRoute nhận đúng 127/128 ID trên mẫu gốc và chọn một nhánh cho toàn bộ 512 lượt đổi yêu cầu. Các quy tắc một tâm và residual cũng đạt 50% nhận diện yêu cầu ở điều kiện đó. Đây là bằng chứng quyết định bám rất mạnh vào đặc điểm không đổi giữa hai câu. Chưa cô lập được nguyên nhân là miền, tên trường, độ dài hay template.
3. **Không thể kết luận tất cả phương pháp đều chỉ hiểu bề mặt.** Bằng chứng nếu chỉ đổi lời là nhạy với cách viết. Nếu chỉ đổi task là thiếu nhạy với thao tác. Muốn nói một dấu hiệu cụ thể chi phối, phải chủ động thay nó độc lập với yêu cầu, làm xung đột hai tín hiệu, đo thay đổi quyết định, giữ nguyên mọi dữ liệu còn lại. [Các giới hạn theo từng paper](reading.md).

Điểm tinh tế nhất của câu 1 là router cần biết **phản ứng nào được yêu cầu trước khi biết đáp án thật**. Nếu buộc nó giải luôn NLI để chọn nhánh, ta đưa một phần lớn công việc của expert vào router. Khi mọi expert đều có thể làm phép phán đoán ấy, cần bằng chứng về lợi thế thực tế từng đường trước khi đặt thêm một ID riêng.

## Câu 2. Thông tin này có tính chất gì, lấy từ đâu?

### Tính chất

- **Có tính quan hệ.** “Contradiction” có thể là tiêu chí chính, ví dụ minh họa hoặc điều được yêu cầu bỏ qua. Ngữ cảnh quyết định vai trò. Cùng từ vựng chưa đủ.
- **Có tính hợp thành.** Toán tử “không thể” thay đổi cách một mệnh đề bên trong quyết định nhiệm vụ. Tín hiệu hữu dụng có thể nằm trong tương tác giữa các thành phần.
- **Phụ thuộc bối cảnh nhưng cần ổn định với cách viết.** Một cách viết mới có thể hỏi cùng thao tác. Một thay đổi nhỏ như hoán đổi phạm vi “không” có thể đổi thao tác. Không thể tối ưu duy nhất tính bất biến với mọi biến đổi nhỏ của prompt.
- **Nằm ở nhiều vị trí.** Có câu chỉ cần đọc instruction. Có câu chứa đại từ, “cái thứ hai”, tên trường, đề xuất trả lời hoặc giá trị được tham chiếu trong phần input. Thông tin có thể cần đồng thời câu dẫn và các vị trí được trỏ tới.
- **Phụ thuộc năng lực sẵn có.** Một phân biệt có thật về ngôn ngữ có thể vô nghĩa với quyết định chọn expert nếu hai expert cho kết quả như nhau. Ngược lại, cùng một thao tác có thể cần expert chuyên miền khác nhau.

### Nên lấy tín hiệu ở đâu?

| Nguồn | Có thể cho biết | Giới hạn cần thử |
|---|---|---|
| Luật, n-gram, tên trường | Cụm đánh dấu rõ, câu dẫn cố định, tên lựa chọn | Một baseline biết từ khóa và vị trí có thể đạt 100% trên khung đơn giản. |
| Trung bình token chưa qua encoder | Chủ đề, từ khóa và sự hiện diện của tên task | Mất thứ tự trên các cặp đã kiểm soát. |
| Trung bình contextual hidden state toàn prompt | Cả nghĩa của chỉ dẫn lẫn miền | Thân bài dài, phong cách và vị trí có thể lấn át hiệu ứng đổi thao tác. |
| Trạng thái vùng instruction sau khi đã đọc cả input | Quan hệ được hỏi trong bối cảnh và cách nó liên hệ tới input | Cần biết ranh giới hoặc học vị trí. Khác chạy encoder chỉ trên instruction. |
| Trạng thái token hay cụm có vai trò | Tiêu chí nào đang được yêu cầu, đối tượng nào đang bị phủ định | Biết span và tên task là giám sát bổ sung. Không tự giải quyết tham chiếu gián tiếp. |
| Attention head hoặc residual trung gian | Những liên kết giữa toán tử và đối tượng có thể chưa hiện trong vector cuối | Trọng số attention không tự chứng minh quan hệ ngữ nghĩa. Không dùng tín hiệu chỉ xuất hiện sau khi expert đã sinh đáp án cho router chạy trước. |
| Mô tả chức năng, ví dụ cho kết quả khác nhau giữa hai yêu cầu | Xác định cần giữ và cần bỏ phân biệt nào khi học bộ đọc | Đây là nguồn giám sát. Không có nhãn đáp án cho query test. Các mô tả và ví dụ có chi phí và có thể thiên lệch. |

**Embedding có đủ không?** Phải nói rõ vector nào và đủ cho lớp bộ đọc nào. Pilot cho thấy cùng encoder, thay toàn câu bằng vùng instruction hoặc vai trò có thể cải thiện lớn. Một probe tốt chứng minh phần nào thông tin khả dụng dưới điều kiện đã thử. Một probe yếu chưa chứng minh encoder không lưu nó. Mạng sau pooling có thể học tổ hợp phi tuyến, nhưng không thể phục hồi một phân biệt đã biến mất chính xác trong vector.

### Giả thuyết đa tạp

Một đám mây điểm trong không gian 1.024 chiều có thể tập trung gần một cấu trúc thấp chiều. Câu hỏi quan trọng hơn là cấu trúc ấy biểu diễn **cái gì**. Nó có thể mô tả thể loại văn bản, độ dài hoặc cấu trúc câu mà không cho biết yêu cầu. Hai thao tác khác nhau có thể nằm trên hai vùng rất gần nhau. Cùng thao tác có thể xuất hiện ở nhiều vùng rời nhau.

Ví dụ cân bằng chỉ gồm hai yếu tố nhị phân. Nếu trục ngang mã hóa tất yếu/bất khả, trục dọc mã hóa dương/âm, bốn góc tạo hai lớp ở hai đường chéo. Hai tâm lớp có thể trùng, các đặc trưng thành phần đều tách tuyến tính, nhưng không đường thẳng nào chia được hai đường chéo. Một phép nhân hai tọa độ đã cho đáp án. Cấu trúc này nằm trên **một mặt phẳng phẳng**. Không cần giả thiết về độ cong để có thất bại của bộ phân lớp tuyến tính.

Trong dữ liệu thực, cosine khi đổi cực tính dưới hai toán tử là số dương ở cả bốn khung mới. Dấu hiệu này phù hợp với mã hóa thành phần khá ổn định. Độ lớn thành phần tương tác nhỏ hơn hai hiệu ứng chính trong phép phân rã đã đo. Không có ước lượng số chiều nội tại, curvature hay geodesic nào trong pilot. [Số liệu và cách phân rã](factor_geometry.csv).

**Thứ tự kiểm chứng hình học đáng làm**

1. Giữ thân và khung, đo vector thay đổi khi đổi đúng một quan hệ. Kiểm tra hướng trung bình có chuyển qua miền, cách nói và tên tiêu chí mới không. Phân tích cả dấu. Trong [pilot](geometry.csv), hướng đổi vai trò trên khung chọn theo vị trí thứ hai có cosine −0,18 với hướng train dù trong chính khung đó các chênh lệch gần song song với nhau.
2. Đo phân tách tuyến tính xuyên điều kiện, rồi thêm tích bậc hai và MLP dưới cùng dữ liệu. Nếu tương tác đơn giản giải được bài toán, chưa cần giả thiết hình học cao hơn.
3. Chỉ khảo sát cấu trúc cong khi một phương pháp tuyến tính **cục bộ** tổng quát tốt trong nhiều vùng, hướng thay đổi trơn theo điều kiện, còn một không gian con chung và các mô hình tương tác đơn giản đều hụt trên tổ hợp mới. Khi đó kiểm tra số chiều nội tại ổn định qua cỡ mẫu và số láng giềng, góc giữa các không gian tiếp tuyến và lợi ích khoảng cách theo đồ thị trên dữ liệu chưa dùng để fit. So với điều kiện tráo nhãn, PCA, kernel và MLP. Một bản đồ 2D trông đẹp không kiểm chứng các điều này.

## Câu 3. Khai thác bằng cách nào?

### Phân định nhiệm vụ cho logic, thống kê và mạng neural

| Bài toán | Cách đơn giản nên thử trước | Khi nào cần nâng cấp? |
|---|---|---|
| Biểu mẫu đã chuẩn hóa, tên và vai trò rõ | Parser hoặc luật lược đồ, đối chứng bằng n-gram | Khi khảo sát ngoài khung cho thấy còn lỗi quan trọng có thể tránh. |
| Tiêu chí hiện diện tường minh | Đo sự khác nhau giữa trạng thái của hai cụm khi đổi vai trò, kiểm tra bộ đọc tuyến tính học trên tiêu chí khác | Khi tên vắng mặt hoặc nhiều lần nhắc, tham chiếu và phủ định làm hỏng liên kết. |
| Không biết token nào có vai trò | Attention pooling học từ task ID hoặc alignment lúc train | Khi bộ đọc học tắt dựa trên vị trí, cần đa dạng hóa tổ hợp và so với đối chứng cùng lượng giám sát. |
| Nhiều thành phần cùng quyết định | Phép tương tác bậc hai, MLP nhỏ và luật logic như mốc tham chiếu có giám sát | Nếu probe riêng đọc tốt nhưng tổ hợp sai, tập trung vào liên kết và tổ hợp. Nếu từng probe đều yếu, xem lại vị trí biểu diễn và dữ liệu trước. |
| Thiếu thông tin xác định ý định | Cần làm rõ chỉ dẫn hoặc chấp nhận nhiều đường hợp lệ | Lựa chọn metric không giải quyết được hai quy ước ẩn cho cùng một quan sát. |

Trong [phép thử nhân tố](factor_scores.csv), hai logistic rồi kết hợp theo bảng chân trị đạt 81,77%/45,14% từng câu/trọn nhóm. MLP học trực tiếp đạt 82,99%/40,97%. Ở phép để riêng họ từ và khung thì cả hai yếu đi rõ. Chưa có bằng chứng cho ưu thế tổng quát của hệ luật. Kết luận hữu ích là **tín hiệu về các thành phần có thể đọc được tốt hơn phán đoán chung trong một số điều kiện**.

### Một cơ chế mình sẽ kiểm tra trước

**Học cách đối chiếu yêu cầu với mô tả chức năng của mỗi expert trên các nhóm phản ví dụ có kiểm soát.** Đây là đề xuất tiếp theo, chưa được đánh giá toàn diện trong các pilot.

1. Khi đăng ký một expert, ghi một mô tả ngắn về điều kiện cho đáp án đúng, đối số liên quan và quy ước trả lời. Ví dụ với BoolQ, True khi câu hỏi có đáp án Yes theo đoạn văn. Với MultiRC, True khi đề xuất trả lời đúng cho câu hỏi theo đoạn văn. Mô tả là metadata có giám sát. Không dùng tên dataset làm khóa và không suy đoán chất lượng expert chỉ từ mô tả.
2. Với từng cặp chức năng dễ nhầm, dùng hai loại ví dụ. Giữ nội dung và đổi yêu cầu để tạo cặp phân biệt. Giữ yêu cầu và đổi dấu hiệu bề mặt để tạo cặp tương đương. Ưu tiên nội dung khiến hai quy tắc **cho nhãn khác nhau**, thêm một phần khiến hai nhãn trùng để ngăn học quy tắc đảo máy móc. Trong CL không replay, có thể dùng ví dụ tổng hợp từ mô tả hoặc câu hiện tại nếu hợp lệ cho cả hai quy tắc. Không giả định mọi task áp dụng được cho cùng nội dung.
3. Mã hóa mô tả mỗi expert một lần. Giữ chuỗi trạng thái token từ một lượt encoder của truy vấn. Mỗi mô tả truy vấn các trạng thái bằng một attention nhỏ dùng chung. Một hàm chung đọc vector thu được cùng mô tả và cho một điểm tương thích. Mã hóa mô tả và truy vấn tách nhau nên không phải chạy từng LoRA. Vẫn có chi phí so khớp tăng theo số mô tả. Nếu chỉ có một tác vụ nhị phân có cấu trúc, dùng quy tắc hoặc bộ đọc đơn giản hơn.
4. Dùng **một mục tiêu** dự đoán tập mô tả hợp lệ trên các nhóm nói trên. Trong trường hợp chỉ một đường hợp lệ, đây là cross-entropy thông thường. Khi có nhiều đường tương đương, tối đa hóa tổng xác suất các đường hợp lệ. Học bộ đọc trên một số họ task phát triển rồi đóng băng trước chuỗi thử. Khi thêm expert chỉ thêm mô tả. Cần báo rõ chi phí tạo và xác nhận metadata, cùng dữ liệu học trước ngoài chuỗi.
5. Kiểm tra trên tổ hợp chưa dùng để học bộ đọc. So cùng dữ liệu với đối sánh mô tả đơn thuần, trung bình vùng chỉ dẫn, linear, attention và MLP. Thử cả bộ đọc được cung cấp span chuẩn để xác định lỗi nằm ở tìm vị trí hay kết hợp thông tin. Nếu cùng dữ liệu giúp một mô hình rất đơn giản đạt tương đương, đóng góp nằm ở cách xác định giám sát và phép đo. Không gán nó cho kiến trúc.

**Tại sao không chỉ học task ID trên các cặp?** Có thể làm và đó là đối chứng bắt buộc. Nhưng một classifier có hai đầu ra cố định có thể học riêng ánh xạ từ chữ “contradiction” tới số 1. Khi thêm chức năng mới, ánh xạ cũ không cho biết một mô tả mới áp dụng thế nào. Kiểm tra bộ đọc chung trên cặp chức năng chưa gặp là phép phân xử giữa việc học danh sách tên và học cách gắn yêu cầu với chức năng.

### Cách kiểm tra phần mới của hướng này

[LoRAUTER](https://arxiv.org/abs/2601.21795) đã truy xuất theo task representation, [PIE](https://arxiv.org/abs/2409.19680) đã học instruction embedding, [SwitchCIT](https://arxiv.org/abs/2407.11780) đã dùng mạng nhỏ đọc instruction. Từ khóa attention, contrastive, geometry hay task description riêng lẻ đều không đủ để phát biểu novelty.

**Gap có thể kiểm nghiệm** — với một tập nhánh học tách biệt và chỉ dẫn tự nhiên, khi nào một bộ chọn có thể nhận ra cùng quy tắc được diễn đạt khác nhau, đồng thời phân biệt các quy tắc dùng cùng token, kể cả khi bổ sung mô tả chức năng chưa từng có lúc học bộ chọn? Bao nhiêu lỗi sinh câu trả lời có thể cứu được bằng phân biệt đó?

Cần giữ riêng bốn phép đo. (i) Đúng từng quyết định và trọn nhóm. (ii) Đúng đầu ra khi dùng router. (iii) Đúng đầu ra khi ép nhánh được chỉ định. (iv) Tỷ lệ câu có ít nhất một nhánh đúng, chỉ đo hậu nghiệm. Báo riêng từng họ thay đổi và từng khung. Nếu chênh lệch chỉ tồn tại trên cách hỏi cài bẫy, nếu luật ngắn đạt ngang trên tất cả dạng mới, hoặc nếu không có nhánh khả dụng để sửa lỗi, động lực cho một method routing mới sẽ yếu.

Chỉ khi kết quả lặp lại qua các họ như kéo theo/tương đương, chọn đối tượng trong văn bản có nhiều thuộc tính, hỏi đáp/kiểm tra câu trả lời, và ít nhất một backbone khác, mới có căn cứ phát biểu rộng hơn về khả năng nhận diện yêu cầu.

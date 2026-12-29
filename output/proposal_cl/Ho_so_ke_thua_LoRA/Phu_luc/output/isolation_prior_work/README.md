# Hai quyết định khi học liên tục bằng các nhánh tham số riêng

[25 công trình và vị trí đối chiếu trong từng bài](evidence.md) · [Số liệu kiểm lại từ O4](o4.csv) · [Mã kiểm tra](verify.py)

Rà soát đến 25/12/2026. Phạm vi là continual learning cho ngôn ngữ, trong đó ít nhất một phần tham số được giữ riêng theo task hoặc theo nhóm. Trường hợp chính là backbone cố định, biết ranh giới khi học, không còn mẫu cũ, test từng truy vấn không có ID. Các giả định khác được đánh dấu trong bảng công trình.

**Một expert đã học có hai giá trị khác nhau.** Thứ nhất, nó có thể trả lời đúng một yêu cầu ngay bây giờ. Thứ hai, nó có thể giúp một thuật toán học ra bộ dự đoán tốt hơn từ dữ liệu mới. Cả hai giá trị đều có thể khác xa độ giống giữa đầu vào hiện tại và bộ dữ liệu từng dùng để huấn luyện expert đó.

Giả thuyết đáng kiểm tra nhất là **cách biểu đạt câu trả lời có thể chi phối việc chọn đường suy luận, trong khi khả năng học lại cách đọc biểu diễn quyết định phần giá trị còn dùng được khi đổi yêu cầu**. Đây là giả thuyết về các điều kiện làm hai quyết định tách nhau. Chưa có bằng chứng rằng chúng luôn tách, hay một encoder dùng chung là bất khả thi.

[1. Xác định task](#identification) · [2. Kế thừa](#inheritance) · [3. Bằng chứng SigRoute](#observations) · [4. Phát biểu gap](#gaps)

<a id="identification"></a>

## 1. Xác định task là xác định điều gì?

### 1.1. Vì sao chọn đúng task từng là mục tiêu tự nhiên?

Ở một số bài toán class-incremental, mỗi lớp chỉ thuộc một task và mỗi head chỉ phát được nhãn thuộc task của mình. Chọn nhầm head loại luôn đáp án đúng. Khi đó độ chính xác toàn hệ bằng xác suất chọn đúng task nhân xác suất phân lớp đúng *với điều kiện đã chọn đúng task*. [Kim và cộng sự, NeurIPS 2022, §2–3](https://arxiv.org/pdf/2211.02633) phân tích task prediction và within-task prediction bằng cross-entropy dưới các giả định tách miền lớp và task. Đẳng thức xác suất ở đây là diễn giải cho hệ chọn cứng với các bộ nhãn rời nhau.

Khi đổi sang text-to-text, nhiều expert có cùng từ vựng đầu ra. Một expert Yelp có thể trả lời đúng review Amazon. Hai expert cùng trả được “Yes” vẫn có thể đang trả lời hai câu hỏi khác nhau. Một truy vấn còn có thể là kết hợp chưa từng có giữa miền nội dung, phép phán đoán và cách xuất kết quả. Lúc đó chưa chắc tồn tại một ID chuẩn duy nhất.

| Thứ cần phân biệt | Ví dụ | Khi nào quan trọng? |
|---|---|---|
| Nguồn dữ liệu | Amazon hoặc Yelp | Có thể mang theo quy ước gán nhãn, khác biệt miền và độ khó. |
| Nội dung và đối tượng | Review nói về camera và pin | Cần xác định thuộc tính mà câu hỏi trỏ đến. |
| Phép phán đoán | Suy ra, mâu thuẫn, hoặc đánh giá cảm xúc về một thuộc tính | Quy định bằng chứng nào quyết định câu trả lời. |
| Quy tắc gán và diễn đạt nhãn | Chia hai mức, năm mức, hoặc đổi từ Good/Bad sang A/B | Hai so với năm mức làm đổi độ chi tiết. A/B với ánh xạ được giải thích rõ có thể chỉ đổi mã. |
| Dấu hiệu bề mặt | Câu dẫn, cách đặt tên trường, thứ tự liệt kê lựa chọn | Có thể dự báo ID gần hoàn hảo trong một benchmark mà mất tác dụng khi thay cách viết. |
| Expert phục vụ | Một hoặc nhiều expert thực sự trả lời tốt | Phụ thuộc trọng số, năng lực làm theo yêu cầu, cách giải mã và tiêu chí chấm. |

Trong ngôn ngữ, instruction vừa có **phần quy định nghĩa** vừa có **phần chỉ báo nguồn**. Xóa cả instruction có thể đồng thời phá hai loại tín hiệu. Thậm chí khi bỏ instruction mà vẫn đoán được ID, nội dung có thể tiết lộ nguồn qua chủ đề và văn phong. Không thể kết luận router hiểu yêu cầu chỉ bằng phép xóa này.

### 1.2. Prior work đã đi đến đâu?

1. **Chọn theo nơi đầu vào thường xuất hiện.** [EPI](https://aclanthology.org/2023.acl-long.612/) dùng tâm lớp và covariance, [PFD](https://proceedings.mlr.press/v267/cheng25j.html) dùng thống kê theo tầng, [Latent-LoRA](https://aclanthology.org/2026.findings-emnlp.1390/) dùng trung bình token và hỗn hợp Gaussian, [GeoRoute](https://arxiv.org/html/2612.34486v1) đo phần dư ngoài không gian con. Các mô hình có độ linh hoạt khác nhau nhưng cùng dựa vào giả thiết “giống đầu vào mà nhánh đã học” là tín hiệu tốt cho quyết định.
2. **Học cách sử dụng module.** [MoCL](https://aclanthology.org/2024.naacl-short.39/), [SAPT](https://aclanthology.org/2024.acl-long.625/) và [GainLoRA](https://proceedings.neurips.cc/paper_files/paper/2025/hash/63692d8d567db671c700df5df912204a-Abstract-Conference.html) cho phép nhiều nhánh cùng đóng góp. [L2R](https://aclanthology.org/2024.findings-emnlp.38/) học router từ mẫu có nhãn sau khi các adapter đã học riêng. Loss đầu ra có thể mang tín hiệu hữu ích hơn ID. Nếu chỉ quan sát một mẫu câu cho mỗi nguồn, cách chọn theo mẫu câu vẫn có thể tối ưu cả loss đầu ra trên tập quan sát.
3. **Khai thác chỉ dẫn hoặc ràng buộc đầu ra.** [SwitchCIT](https://arxiv.org/pdf/2407.11780v2) đã phân loại từ instruction. [GRID](https://arxiv.org/pdf/2507.14725v4) đã xử lý nhãn mơ hồ và giải mã theo tập ứng viên. [TILA-CT](https://arxiv.org/pdf/2611.11684) dùng key lấy từ bộ nhớ chuyên biệt, rồi so sánh với ép đúng đường tính toán. Vì vậy, nhận thấy prompt quan trọng, chuẩn hóa nhãn hay có thêm phép đo oracle đều đã có tiền lệ.

### 1.3. Hai trở ngại lý thuyết khác nhau

**Thiếu thông tin trong truy vấn.** Giả sử cùng một văn bản và cùng một instruction tương ứng hai quy ước gán nhãn ẩn, xác suất bằng nhau, một bên đòi Yes còn bên kia đòi No. Mọi hệ chỉ thấy truy vấn đó đạt tối đa 50% trên cặp này. Nếu hai nguồn đồng ý đáp án, ID vẫn có thể bất định nhưng trả lời đúng cả hai là khả thi. Phải phân biệt thiếu thông tin cần thiết để trả lời với thiếu thông tin về nguồn.

**Thiếu biến thiên trong dữ liệu học.** Giả sử mọi review sản phẩm đều yêu cầu năm mức, mọi review phim đều yêu cầu hai mức. Một router chọn theo chủ đề và một router chọn theo yêu cầu có thể khớp tuyệt đối trên cả train lẫn test cùng phân phối. Chúng bất đồng khi hỏi hai mức trên review sản phẩm. Lần này yêu cầu đã rõ trong truy vấn. Dữ liệu quan sát thiếu tổ hợp cần thiết để kiểm tra quy tắc nào đang chi phối. Một backbone pretrained có thể mang sẵn thiên hướng giúp làm đúng, nhưng accuracy trên phân phối cũ chưa xác nhận điều đó.

Đây còn là khác biệt giữa **thông tin nằm trong vector** và **thông tin thực sự được quy tắc chọn nhánh sử dụng**. Một vector mã hóa cả miền lẫn yêu cầu vẫn có thể cho kết quả so khớp chủ yếu do khác biệt giữa các miền. Với trung bình embedding token thuần túy, có một giới hạn mạnh hơn. Hai câu chỉ hoán vị cùng tập token sẽ có cùng vector nếu bỏ vị trí và giữ nguyên token hóa. Khi đổi vai trò chủ thể và đối tượng làm đổi nghĩa, mọi hàm chỉ nhận vector này đều mất khả năng phân biệt hai câu đó. Giới hạn này không tự động áp dụng cho trung bình các trạng thái đã qua Transformer.

### 1.4. Điểm nào phản ánh thiệt hại vì chọn sai?

Với một truy vấn đã quan sát, dự đoán ID tối ưu chọn **nguồn có xác suất cao nhất**. Để trả lời, ta muốn chọn **đường tính toán có chất lượng kỳ vọng cao nhất**. Hai quy tắc trùng nhau, chẳng hạn khi chỉ đúng nguồn mới có thể trả lời đúng và lợi thế của đúng nguồn bằng nhau giữa mọi nguồn. Ngay cả khi bộ nhãn rời nhau, độ thành thạo rất khác nhau giữa các expert cũng có thể làm hai thứ hạng khác nhau khi nguồn còn bất định.

Giả sử 100 câu có cùng tín hiệu mà router quan sát được, trong đó 60 câu từ A, 40 từ B. Mỗi expert vẫn đọc được toàn văn. Expert A đúng 54 câu của A và 4 câu của B. Expert B đúng 48 câu của A và 36 câu của B. Mỗi expert giỏi nhất trên miền mình học. Chọn theo nguồn phổ biến nhất sẽ lấy A và đúng 58 câu. Chọn B đạt 84 câu. Đây là ví dụ giả định cho thấy tối ưu ID và tối ưu câu trả lời có thể khác nhau ngay cả khi từng expert thật sự chuyên môn hóa.

Với EM và bank cố định, có một phép kiểm tra chính xác, không cần giả định xác suất.

> Số câu đúng khi ép ID trừ số câu đúng khi route bằng số câu bị đổi từ đúng sang sai trừ số câu được đổi từ sai sang đúng.

Vì thế, **oracle ID là mốc so sánh với một quy tắc chọn**, không bảo đảm chặn trên mọi router. “Có ít nhất một expert trả lời đúng” là một chặn trên hậu nghiệm cho chọn một expert trong bank cố định với cách giải mã cố định. Nó nhìn đáp án thật và không phải cách triển khai. Nếu mọi expert đều sai, không có quyết định chọn đơn nào cứu được câu đó.

### 1.5. Cần biến thiên ngôn ngữ nào để nhận ra cơ chế?

| Can thiệp có đối chứng | Ví dụ | Điều cần quan sát |
|---|---|---|
| Giữ nghĩa, đổi lời | “Giả thuyết có suy ra được không?” và “Thông tin đã cho có đủ để kết luận giả thuyết không?” | Cả hai trả lời đúng. Hai expert đều tốt thì đổi ID vẫn chấp nhận được. |
| Giữ nội dung và từ vựng đáp án, đổi phép phán đoán | Tiền đề “Lan nuôi một con mèo”. Giả thuyết “Lan nuôi một con vật”. Hỏi *có suy ra* và *có mâu thuẫn*, cùng Yes/No. | Đáp án lần lượt Yes và No. Cần thêm cặp trung lập cho No/No để loại quy tắc đảo nhãn máy móc. |
| Giữ đoạn văn và phép phán đoán, đổi đối tượng | “Camera rất nét nhưng pin quá tệ.” Hỏi hài lòng về camera hoặc pin, cùng Yes/No. | Phải đổi đáp án theo đối tượng. Cân bằng thứ tự xuất hiện để tránh học vị trí. |
| Giữ phép phán đoán, đổi mã | A = tích cực, B = tiêu cực rồi đổi ánh xạ theo chỉ dẫn rõ ràng. | Tách đúng phán đoán sau giải mã khỏi việc tuân thủ cách mã hóa. |
| Đổi miền, giữ yêu cầu và định nghĩa nhãn | Cùng quy tắc đánh giá cảm xúc cho sản phẩm và nhà hàng. | Đo chất lượng theo miền. Không bắt buộc dùng cùng expert vì chuyên môn miền có thể có ích thật. |

Với mỗi cặp, đánh giá cả hai câu đúng, chênh lệch so với ép từng đường khả thi và độ hợp lệ của đầu ra. Chỉ quy lỗi cho router khi có đường khác thực sự làm được. Nếu một expert tự xử lý cả hai yêu cầu thì giữ nguyên đường là hợp lý. Các câu tự dựng ở đây là ví dụ phân tích, chưa phải kết quả thí nghiệm.

<a id="inheritance"></a>

## 2. Học task mới thì “kế thừa” chính xác là gì?

### 2.1. Ba kết quả khác nhau thường cùng được gọi là transfer

| Kết quả | So sánh cần có | Có thể kết luận đến đâu? |
|---|---|---|
| Dùng trực tiếp kiến thức đã học | Expert cũ với backbone, cùng đầu vào, tập nhãn, cách giải mã, chưa cập nhật trên đích | Nguồn đang giải được bao nhiêu phần của task đích. |
| Học tốt hơn nhờ mô-đun cũ vẫn được đọc khi test | Cùng cách học cho đích với và không có nguồn cũ, chấm mỗi hệ theo cách sử dụng được thiết kế | Giá trị của việc cho phép dùng lịch sử đối với hệ mới. Đây là forward transfer hợp lệ cho một hệ mô-đun. |
| Tri thức được chuyển vào nhánh mới | Hai nhánh đích có cùng cấu trúc, học với và không với nguồn, đều chạy độc lập khi test | Nguồn làm thay đổi năng lực mà nhánh mới tự thực hiện được. Cần thêm đối chứng nếu muốn quy phần tăng cho nội dung đặc thù của nguồn. |

Ví dụ, [Progressive Prompts](https://arxiv.org/pdf/2301.12314) và [GeoRoute chia sẻ](https://arxiv.org/html/2612.34486v1) cho phép tiếp tục đọc nguồn. [TORA](https://arxiv.org/pdf/2610.01702) khởi tạo nhánh mới từ trọng số cũ, rồi có thể dùng nhánh đích riêng. [L2R](https://aclanthology.org/2024.findings-emnlp.38/) tách bước học router sau khi học từng adapter. Cả ba đều có thể hữu ích, nhưng mỗi thiết kế hỗ trợ một kết luận khác nhau. Việc tháo một module mà hệ đã học phụ thuộc vào ở test có thể gây lệch phân phối. Đo khả năng chạy độc lập cần huấn luyện hai hệ cùng có giao diện độc lập ngay từ đầu.

Để nói về **học task mới**, đại lượng trung tâm nên là một hiệu số có điều kiện.

> Lợi ích của nguồn e với đích t qua cách học A ở ngân sách n = điểm trên đích chưa thấy sau khi học với e − điểm sau khi học cùng cách với nguồn tham chiếu.

Ở đây dữ liệu học, ngân sách cập nhật, quy tắc chọn checkpoint, thông tin nhãn và dạng đầu ra cần tương ứng. Nếu thêm nguồn cũng tăng số tham số sử dụng, hiệu số đo lợi ích tổng của thiết kế. Cần mốc tương đương dung lượng khi muốn quy lợi ích cho nội dung đã học. Một ngân sách nhỏ cho biết hiệu quả ở mức đó. Để khẳng định học nhanh hơn cần so đường học theo số ví dụ hoặc số bước.

Nguồn tham chiếu phụ thuộc phát biểu. So với backbone tách phần tăng ngoài tiền huấn luyện. So với nguồn cũ ngẫu nhiên cùng năng lực hoặc được huấn luyện tương đương kiểm tra giá trị của *chọn nguồn*. So với nguồn giả hoặc đầu ra bị hoán vị phù hợp giúp kiểm tra tín hiệu đặc thù. Với nhiều nguồn đang hoạt động, cần nói rõ giữ lại những nguồn nào khi bỏ e. Hai nguồn thay thế được cho nhau có thể đều hữu ích khi đứng riêng và cùng có đóng góp biên gần 0 khi nguồn kia còn hiện diện.

### 2.2. Vì sao một độ tương tự task không đủ?

**Lý do 1. Phân phối đầu vào không xác định quy tắc trả lời.** Cùng tập câu có thể dùng để phân loại thái độ về dịch vụ hoặc chất lượng sản phẩm. Nếu quan sát chỉ phần thân bài, hai phân phối đầu vào giống hệt nhau. Nếu có cả instruction, khác biệt trở nên quan sát được nhưng độ lớn của khoảng cách giữa hai câu lệnh vẫn chưa nói biểu diễn nào tốt cho cách học dự định. Một phép so phân phối hoàn hảo cũng thiếu thông tin về cách từng expert xử lý đầu vào.

**Lý do 2. Khả năng dùng lại có hướng.** Giả sử nguồn năm mức đã học thứ tự từ rất tiêu cực đến rất tích cực. Có thể gộp về hai cực khi quy tắc xử lý trung tính đã xác định. Một bit cảm xúc không khôi phục được cường độ nếu chỉ có đầu ra nhị phân. Tuy nhiên trạng thái ẩn của expert nhị phân có thể vẫn giữ cường độ. Sự bất đối xứng là của thông tin được phép đọc. Trong thực tế hai bộ dữ liệu còn có ranh giới gán nhãn khác nhau. Một khoảng cách đối xứng đơn thuần không mô tả được cả hai chiều nếu các lợi ích thật sự khác nhau.

**Lý do 3. Một nguồn chỉ hữu ích tương đối với thứ người học còn thiếu.** Xét hai expert minh họa. A sinh đúng từ nhãn theo định dạng quen thuộc nhưng cũng chỉ làm được những câu backbone đã giải được. B sinh sai mã đầu ra, song biểu diễn phân tách tốt một thuộc tính mà backbone khó đọc bằng ít dữ liệu. Khi chọn câu trả lời ngay, A đáng dùng hơn B. Khi học một head mới, B có thể hữu ích hơn A. Khi chỉ được phép chưng cất xác suất trên đúng các từ nhãn đích, thông tin trong B có thể lại không được truyền sang.

**Lý do 4. Cách học thay đổi giá trị của cùng một nguồn.** Với head tuyến tính, điều quan trọng là cấu trúc có thể đọc bằng một biên tuyến tính từ ít nhãn. Nếu hai biểu diễn chỉ khác bởi biến đổi tuyến tính khả nghịch, tập dự đoán có thể biểu diễn bằng head tuyến tính ở hai bên là như nhau. Với ít mẫu, cách chuẩn hóa, phạt trọng số và điều kiện tối ưu vẫn có thể khiến kết quả khác nhau. Vì vậy ngay cả head tốt hơn cũng chưa chứng minh nguồn có thêm tri thức ngữ nghĩa hoàn toàn thiếu ở backbone. Với warm init, quỹ đạo tối ưu mới là yếu tố liên quan. Với KD, quan trọng là phần tín hiệu mà nhãn cứng, backbone và regularization đơn thuần chưa cung cấp.

Có thể thấy giới hạn này bằng một ví dụ chính xác hơn. Giả sử hai expert cho **phân phối xác suất đầu ra hoàn toàn bằng nhau trên mọi câu đích**. Cả hai dự đoán theo đặc trưng thứ nhất. Ở đặc trưng thứ hai mà đầu ra cũ bỏ qua, expert A lưu dấu hiệu phân biệt nhãn đích hoàn hảo, còn B chỉ lưu một hằng số. Giả sử đặc trưng thứ nhất độc lập với nhãn đích cân bằng. Một head mới đọc hai tọa độ có thể học phân biệt bằng A, trong khi B không có tín hiệu vượt mức ngẫu nhiên trong hai tọa độ đó. Nếu chỉ truyền xác suất cuối bằng KD, hai teacher lại giống hệt nhau với student. Không bộ chọn nào chỉ thấy xác suất cũ có thể xác định expert nào mang dấu hiệu thứ hai khi hoán đổi A và B. Phản ví dụ này giải thích một giới hạn về **thông tin quan sát được**. Nó không khẳng định điều này đã xảy ra với checkpoint O4.

**Lý do 5. Hai bài toán có lượng thông tin giám sát khác nhau.** Lúc phục vụ chỉ có một câu và không có đáp án. Khi học, có cả tập hỗ trợ với nhãn, có thể quan sát lỗi và sự thay đổi của người học. Tuy nhiên chỉ quan sát kết quả sau khi học với nguồn đã chọn thì thiếu kết quả nếu dùng nguồn khác. Ngay cả đánh giá trực tiếp mọi expert cũ trên tập hỗ trợ cũng chỉ cho biết điểm trước thích nghi. Muốn xác nhận một quy tắc chọn nguồn, cần có những cặp nguồn–đích đã thực sự được thích nghi để so với lựa chọn khác và lựa chọn không dùng lịch sử.

### 2.3. Prior work đã bác bỏ những phát biểu gap nào?

- “Chưa có ai kết hợp routing với kế thừa.” [Expert Gate](https://arxiv.org/pdf/1611.06194), [EPI](https://aclanthology.org/2023.acl-long.612/), [MoCL](https://aclanthology.org/2024.naacl-short.39/), [SAPT](https://aclanthology.org/2024.acl-long.625/) và [GeoRoute](https://arxiv.org/html/2612.34486v1) đã làm theo nhiều cách.
- “Chưa có ai so transfer dương và âm theo cặp hay nhận thấy cùng cặp phụ thuộc thuật toán.” [SHLPT, bảng 5](https://aclanthology.org/2024.findings-acl.650.pdf) cho MNLI → CB lần lượt 87,50 khi học riêng, 83,93 khi khởi tạo từ nguồn và 91,67 khi thêm hai loss tương phản. [TORA](https://arxiv.org/pdf/2610.01702) cũng có đối chứng ép khởi tạo.
- “Cần bỏ embedding vì không có ai xét đặc trưng của quá trình học.” [TreeLoRA](https://proceedings.mlr.press/v267/qian25b.html), [ASO-LoRA](https://aclanthology.org/2026.acl-long.842/), [TORA](https://arxiv.org/pdf/2610.01702) và [FiUni](https://aclanthology.org/2026.findings-emnlp.721/) đã xét gradient, attribution, tham số hoặc Fisher ở những mức khác nhau.
- “Kiểm tra tập nhãn và cho expert cũ làm thử sẽ giải quyết việc chọn nguồn.” [GeoRoute](https://arxiv.org/html/2612.34486v1) đã kiểm tra cả hai. Câu hỏi còn lại là mức độ tin cậy của các tiêu chí đó khi cách mượn tri thức thay đổi, đặc biệt khi đầu ra riêng có thể học lại.

Những tiền lệ này đặt ra yêu cầu cụ thể hơn cho SigRoute. Cần dự báo **khi nào quyết định phục vụ có thể dùng lại làm quyết định học** và **mất bao nhiêu nếu dùng sai**, kể cả ở các tổ hợp mà dữ liệu chuẩn khiến hai quyết định có vẻ giống nhau.

<a id="observations"></a>

## 3. Đọc lại SigRoute dưới hai câu hỏi

### 3.1. Định tuyến ở thời điểm suy luận

[Thử nghiệm prompt đã có](../acl_revision/README.md) dùng T5-Large, bank lịch sử O4 seed 7, fit router bằng 128 câu mỗi task. Đây là kiểm tra trên một bank cố định. Các expert không bị giới hạn ở 128 câu.

| Thay đổi | Kết quả | Diễn giải có giới hạn |
|---|---|---|
| Mahalanobis một tâm trên 720 prompt gốc | 720 đúng ID, 605 EM | Trên mẫu này, ngay cả chọn ID hoàn hảo cũng còn 115 câu sai. |
| Bỏ Definition cả lúc fit và chấm router, vẫn đưa nguyên prompt cho expert | 703 đúng ID, 601 EM | Trong 17 lỗi nguồn, mất 5 câu đúng và sửa được 1. Phần còn lại của input có tín hiệu mạnh về nguồn. |
| 96 review, mỗi review có hai yêu cầu và hai cách viết | Cùng quy tắc một tâm chọn đúng họ nhãn 205/384, có 151 EM. SigRoute được 202 và 147. | Khi miền được giữ còn yêu cầu thay đổi, nhận diện nguồn không đảm bảo chọn được expert phù hợp. |
| Đọc danh sách nhãn tường minh rồi chọn expert đến sớm nhất có cùng tập nhãn | 316/384 EM. Dùng thêm SigRoute trong nhóm đạt 324/384. | Phần tăng thêm 2,08 điểm có khoảng bootstrap 95% từ −2,08 đến +6,25. Phần lớn cải thiện quan sát được đến từ ràng buộc đầu ra. |
| Probe hậu nghiệm, 32 review train biểu diễn theo cả hai yêu cầu để fit hai tâm theo yêu cầu | Cùng encoder T5, đúng họ nhãn trên cách viết B là 174/192, SigRoute ban đầu 97/192. | Có tín hiệu về yêu cầu trong vector. Probe được thêm giám sát và còn thấy từ nhãn. Chưa chứng minh hiểu phép phán đoán. |

Hai cách kiểm tra đầu có ID nguồn chuẩn. Ở phép thử mới, “đúng họ” chỉ xét tập nhãn expert đã học, có nhiều lựa chọn hợp lệ. Không trừ hai tỷ lệ rồi gọi đó là mức sụt accuracy cùng một bài toán. Giới hạn 50% cho quyết định chỉ dựa vào thân review áp dụng cho *chọn họ nhãn* trên hai yêu cầu cân bằng. Một expert đa năng vẫn có thể trả lời tốt cả hai. Dữ liệu này thay đồng thời số mức và từ nhãn, nên chưa giải quyết trường hợp hai phép phán đoán cùng dùng Yes/No.

Đây là bằng chứng thăm dò. Không coi 384 lượt là 384 review độc lập. Phiên bản dev và test cục bộ của dữ liệu lịch sử trùng nhau, trong khi log có chọn checkpoint theo dev. Không đủ thông tin để xác nhận tập dev đã dùng trên máy huấn luyện. Xem [thiết kế cặp](../acl_revision/probe/contract.md), [thống kê đổi ID](../acl_revision/probe/summary.csv) và [probe bổ sung](../acl_revision/probe/diagnostic.md).

### 3.2. Giá trị nguồn cũ khi thay cách thích nghi

Để tránh lẫn giữa một kho lịch sử học nhiều dữ liệu và một nhánh mới học ít, dưới đây chỉ dùng [thí nghiệm MNLI 128 mẫu đã có](../o4_sequential/README.md). Tính lại từ [dự đoán từng câu](../o4_sequential/predictions.csv) trên 14 task sau MNLI. Cả hai bên biết task đích và tập nhãn. Ở cột trực tiếp, mỗi bên buộc chọn nhãn theo log xác suất. Ở cột sau thích nghi, mỗi bên học head tuyến tính độc lập từ trạng thái decoder trên cùng 128 mẫu đích. Cột cuối lấy hiệu giữa **hai hệ đều đã học head**.

| Đích | MNLI và backbone trực tiếp | Chênh lệch trực tiếp | MNLI và backbone đã học head | Chênh lệch sau học head |
|---|---:|---:|---:|---:|
| CB | 81,55 và 51,79 | +29,76 | 94,64 và 94,64 | 0,00 |
| Amazon | 15,63 và 21,35 | −5,73 | 48,61 và 27,95 | +20,66 |
| Yelp | 22,40 và 20,83 | +1,56 | 42,53 và 24,83 | +17,71 |
| MultiRC | 69,88 và 53,01 | +16,87 | 62,65 và 66,27 | −3,61 |
| Yahoo | 8,85 và 8,33 | +0,52 | 20,49 và 31,42 | −10,94 |
| Trung bình đều 14 task | 48,23 và 43,59 | +4,63 | 66,47 và 63,67 | +2,80 |

Điểm EM tính theo phần trăm, hiệu tính trước khi làm tròn. [Đủ 14 task và các khoảng riêng](o4.csv). Ba seed chia sẻ một bộ train cho từng task. Có 2.351 câu chấm trên 14 task. Khoảng bootstrap có điều kiện trên thứ tự, task và mẫu train cố định. Trên Amazon, khoảng 95% của hai chênh lệch lần lượt là [−11,46, 0,00] và [+10,42, +30,73]. Trên CB là [+14,29, +45,24] và [−8,33, +8,93]. Hai khoảng riêng không phải khoảng cho hiệu giữa chúng. Các ví dụ được chọn sau khi xem kết quả, chưa điều chỉnh nhiều so sánh.

Diễn giải thận trọng nhất là một ngưỡng yêu cầu nguồn thắng backbone **trước khi học head** sẽ loại MNLI cho Amazon nếu dùng chính các ước lượng điểm này. Trong dữ liệu hiện có, đây lại là đích có lợi thế sau học head lớn nhất của nguồn MNLI. Kết quả không cho biết MNLI là nguồn tốt nhất cho Amazon, không đánh giá trực tiếp ngưỡng của GeoRoute và không chứng minh MNLI đã học tri thức cảm xúc. Còn có thể có thay đổi về độ dễ đọc đặc trưng và hình học của bài toán khớp head. Với CB, cả hai hệ sau học head đều đã gần trần.

Trường hợp [Yelp → Amazon qua KD](../amazon_teacher/README.md) bổ sung một góc nhìn khác. Teacher lịch sử đạt 57,55% EM khi dùng trực tiếp. Student KD hơn không KD 1,34 điểm, khoảng bootstrap qua bộ mẫu, seed và câu chấm từ −4,03 đến +6,22. Hoán vị trong cùng nhãn vẫn cho điểm tương tự. Đối chứng giữ lại thông tin theo lớp, chỉ phá liên kết đặc thù từng câu. Vì vậy chưa thể quy phần tăng cho tri thức riêng từng mẫu, cũng chưa thể kết luận mọi hiệu ứng chỉ là regularization. Không so trực tiếp hai thí nghiệm khác bank và tập chấm.

Có thể chạy lại phép tổng hợp mới bằng `python3 output/isolation_prior_work/verify.py` từ thư mục dự án. Mã dùng thư viện chuẩn, kiểm tra từng điểm theo seed và từng chênh lệch với báo cáo cũ, lấy lại khoảng từ [contrasts.csv](../o4_sequential/contrasts.csv). Không có lượt huấn luyện mới.

<a id="gaps"></a>

## 4. Phát biểu research gap

### Gap 1 — Nhận diện yêu cầu khi nguồn dữ liệu không còn quyết định câu trả lời

> Trong các hệ ngôn ngữ cô lập tham số, khi miền nội dung, phép phán đoán và quy ước đầu ra thường đi cùng nhau trong dữ liệu học, các phép đo nhận diện task theo dataset chưa xác định được hệ có chọn đúng năng lực khi ba yếu tố này được kết hợp lại hay không. Cần định lượng phần sai số do chọn đường, với cùng nội dung nhưng đổi yêu cầu, cũng như với cùng yêu cầu nhưng đổi cách nói hoặc miền.

**Câu hỏi phân xử** là khi đã cố định cả nội dung lẫn các từ nhãn, đổi quan hệ cần suy luận có tạo ra lỗi có thể tránh bằng một đường khác trong bank hay không. Nếu không có lỗi đáng kể, hoặc không expert nào thực hiện được yêu cầu thay thế, động lực làm router mới ở đây yếu. Nếu chỉ cần đọc tập nhãn là đủ, kết luận phải dừng ở tương thích đầu ra.

### Gap 2 — Dự báo đóng góp khi học từ ít mẫu

> Khi task đích đến và chỉ còn các nhánh nguồn đóng băng, chưa rõ mức độ mà sự gần gũi đầu vào, trùng nhãn hoặc khả năng giải trực tiếp dự báo được lợi ích biên sau một cách thích nghi xác định. Đặc biệt cần nhận diện những nguồn bị bỏ qua vì đầu ra hiện tại không phù hợp nhưng hữu ích sau khi học lại cách đọc, và những nguồn mạnh trực tiếp nhưng dư thừa so với backbone đã thích nghi.

**Câu hỏi phân xử** là với cùng ngân sách và cùng cách học, quy tắc chọn nguồn có dự đoán được dấu và thứ hạng lợi ích trên các đích chưa dùng để xây quy tắc, kể cả phương án không mượn nguồn hay không. Cần có đối chứng với nguồn ngẫu nhiên và nguồn tốt trực tiếp. Nếu các tín hiệu sẵn có đã chọn ngang mức tốt nhất trong sai số, hoặc mọi nguồn đều tương đương sau thích nghi, chưa có động lực phát triển bộ chọn mới.

### Luận điểm nối hai gap

**Trong CL cô lập tham số, quan hệ “có thể trả lời thay nhau” và quan hệ “có thể giúp nhau học” trùng nhau trong những điều kiện nào của ngôn ngữ và cách thích nghi?**

Phát biểu này có giá trị nếu chỉ ra được điều kiện dự báo sự trùng hoặc tách trên những tổ hợp mới. Cần giữ cố định năng lực của bank, so quyết định phục vụ với **chất lượng đáp án**, so quyết định học với **lợi ích sau thích nghi so với mốc phù hợp**. Có thể dùng chung một biểu diễn. Một điểm tương tự duy nhất chỉ được biện minh khi nó xếp hạng tốt cho cả hai mục tiêu.

Với bằng chứng hiện có, **gap 2 có tín hiệu trực tiếp mạnh hơn về vai trò của cách thích nghi**. Gap 1 đã có bằng chứng về tương thích đầu ra, còn phần ngữ nghĩa độc lập với từ nhãn vẫn là giả thuyết. Phần giao đáng theo đuổi là xác định được điều kiện giúp nhánh cũ chuyển từ “khó dùng ngay” sang “hữu ích để học”. Nhận xét hai đại lượng khác nhau, tự nó, chưa phải đóng góp mới.

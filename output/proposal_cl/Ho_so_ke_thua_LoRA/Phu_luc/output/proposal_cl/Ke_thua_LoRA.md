# Chuyển giao giữa các nhánh LoRA cô lập trong học liên tục của mô hình ngôn ngữ lớn

*Bản thảo đề xuất nghiên cứu*

**Tóm tắt.** Một mô hình có thể duy trì điểm cao trên mọi nhiệm vụ đã học dù luôn bắt đầu nhiệm vụ mới từ cùng một mô hình nền. Chúng tôi nghiên cứu cách khai thác kinh nghiệm cũ trong điều kiện không lưu mẫu và không biết mã nhiệm vụ khi suy luận. Hệ thống đóng băng từng nhánh LoRA để bảo toàn hành vi khi nhánh được gọi. Khi học nhiệm vụ mới, hệ thống so sánh các phép cập nhật cùng hạng, khác nhau về số hướng đầu vào mượn từ lịch sử. Tiêu chuẩn lựa chọn là mức giảm tổn thất dự kiến trên một phần dữ liệu sau một bước học trên phần khác. Dù chọn phương án nào, hệ thống vẫn lưu các hướng do dữ liệu hiện tại đề xuất độc lập với lịch sử. Chúng tôi chỉ ra vì sao chỉ lưu hướng đã dùng có thể giới hạn khả năng tích lũy và phân tích cách lỗi định tuyến ảnh hưởng đến lợi ích chuyển giao. Hiệu quả trên mô hình ngôn ngữ lớn vẫn là giả thuyết cần kiểm chứng.

## 1. Bài toán

Một mô hình ngôn ngữ lần lượt được tinh chỉnh để phân loại nhận xét phim, dự đoán số sao của đánh giá nhà hàng rồi dự đoán số sao của đánh giá sản phẩm. Khi nhận một nhận xét phim sau lần tinh chỉnh cuối cùng, mô hình phải còn thực hiện được yêu cầu ban đầu. Khi học đánh giá sản phẩm, mô hình cũng có cơ hội tận dụng những gì nó đã học về cảm xúc và mức độ hài lòng. Yêu cầu thứ nhất có thể được đáp ứng bằng cách cất riêng từng bộ tham số. Yêu cầu thứ hai phụ thuộc vào thông tin có thể đi từ một lần học sang lần kế tiếp.

### 1.1. Điều kiện học và suy luận

Xét một chuỗi nhiệm vụ văn bản. Tại bước $t$, hệ thống biết ranh giới nhiệm vụ và nhận tập huấn luyện $D_t$ gồm các cặp yêu cầu $x$ và chuỗi trả lời $y$. Yêu cầu gồm chỉ dẫn, nội dung và các lựa chọn nếu giao thức cung cấp. Sau bước này, hệ thống xóa các mẫu, đặc trưng từng mẫu và trạng thái tối ưu, chỉ giữ mô hình nền, các nhánh đã học và thống kê tổng hợp. Không có kho mẫu cũ, phát lại dữ liệu sinh hay dữ liệu của nhiệm vụ tương lai. Bộ đánh giá giữ riêng các tập kiểm tra.

Lúc suy luận, mỗi yêu cầu thuộc một nhiệm vụ đã học. Hệ thống nhận từng yêu cầu riêng lẻ, không có mã nhiệm vụ, thứ tự học, nhãn thật hay thông tin về thành phần của lô kiểm tra. Mô hình sinh câu trả lời trên cùng một bộ từ vựng. Với bài toán phân loại, tên nhãn được sinh như một chuỗi token. Quy tắc giải mã không được chọn theo mã nhiệm vụ thật. Chỉ bộ đánh giá dùng mã này để chấm theo thước đo quy định cho từng nhiệm vụ.

### 1.2. Hai yêu cầu đối với một hệ học liên tục

**Duy trì năng lực cũ.** Ta cần biết một câu mà hệ thống từng trả lời đúng có còn được trả lời đúng sau các bước học tiếp theo hay không. Với một mô hình nền bất biến và các nhánh hoàn toàn tách biệt, cùng một nhánh sẽ cho cùng kết quả dưới phép giải mã xác định. Tuy nhiên, yêu cầu cũ có thể bị chuyển sang nhánh mới. Vì vậy, việc bảo toàn tham số chỉ giải quyết một phần của bài toán duy trì năng lực.

**Tiếp thu và chuyển giao.** Chất lượng ngay sau khi học cho biết hệ đạt được gì trên nhiệm vụ mới. Để biết kinh nghiệm cũ đóng góp bao nhiêu, cần so với một hệ bắt đầu từ cùng mô hình nền, học cùng dữ liệu hiện tại và có cùng khả năng thích nghi nhưng không được đọc lịch sử. Chúng tôi gọi chênh lệch sau khi học này là chuyển giao về trước (forward transfer, FWT). Khả năng làm nhiệm vụ trước khi thấy bất kỳ mẫu học nào là một đại lượng riêng.

Mục tiêu là tăng lợi ích từ lịch sử trong khi duy trì chất lượng các nhiệm vụ cũ khi hệ thống tự chọn nhánh. Một hệ có thể quên ít vì học yếu ngay từ đầu. Một hệ khác có thể học nhanh hơn nhờ lịch sử nhưng mất toàn bộ lợi thế khi phải tự nhận diện yêu cầu. Cả hai trường hợp đòi hỏi theo dõi chất lượng lúc vừa học và chất lượng sau các bước tiếp theo.

## 2. Các nghiên cứu liên quan

### 2.1. Cô lập tham số và khả năng truy xuất

LoRA biểu diễn phần thay đổi của một ma trận trọng số bằng tích hai ma trận hạng thấp. Khi lưu một tích riêng cho từng nhiệm vụ, hệ thống có thể khôi phục chính xác phép biến đổi cũ bằng cách kích hoạt lại đúng nhánh.[^1] EPI kết hợp cô lập tham số với nhận diện nhiệm vụ bằng khoảng cách Mahalanobis tới tâm của các lớp, dùng chung một ước lượng hiệp phương sai.[^2] Any-SSR học bộ định tuyến bằng bình phương tối thiểu đệ quy.[^3] Latent-LoRA ước lượng phân phối đặc trưng để xác định trọng số các adapter.[^4]

GeoRoute mô tả mỗi nhiệm vụ bằng một không gian con affine của trạng thái ẩn. Điểm của một nhiệm vụ cũ trên cùng đầu vào không đổi khi thêm nhiệm vụ mới. Điều này loại bỏ thay đổi thứ hạng giữa các ứng viên cũ. Một ứng viên vừa được thêm vẫn có thể thắng. GeoRoute còn cho phép chia sẻ expert khi các nhiệm vụ có tập câu trả lời tương thích và expert cũ đã giúp cải thiện dự đoán trực tiếp.[^5] Điều kiện này thích hợp khi cần gọi lại cả phép biến đổi cũ. Nếu chỉ mượn một số hướng biểu diễn rồi học cách sử dụng chúng cho đầu ra mới, tính tương thích của hai bộ nhãn trở thành một câu hỏi khác.

### 2.2. Tận dụng các nhiệm vụ đã học

MoCL kết hợp các module cũ với module mới trong khi học.[^6] SAPT dùng chung cơ chế attention cho tổ hợp tham số lúc học và lúc suy luận, đồng thời dùng dữ liệu sinh để bảo toàn sự lựa chọn trước đây.[^7] PFD sử dụng phân phối đặc trưng theo tầng để chọn những khối LoRA phù hợp.[^8] Các phương pháp này cho thấy việc sử dụng lại nhiều nhánh có thể thực hiện ở nhiều mức. Khi một cơ chế chọn nhánh đồng thời chi phối cách học và cách trả lời, một thay đổi về điểm cuối có thể bắt nguồn từ một trong hai giai đoạn.

Một hướng khác xem xét phần nào của cập nhật cũ có thể tái sử dụng. TRGP đo độ lớn của gradient chiếu lên không gian đầu vào của các nhiệm vụ trước.[^9] LoDA xây dựng các không gian chung và riêng dựa trên tổng bình phương độ lớn của đặc trưng sau phép chiếu, cố định phép chiếu xuống và học phép chiếu lên.[^10] READ cho phép kỹ năng mới truy cập không gian đầu vào của các adapter đã có qua liên kết một chiều.[^11] Trong lĩnh vực xử lý ảnh, COLORS duy trì các adapter cũ khi bổ sung cấu trúc dùng chung từ các thành phần đã học.[^12] Các tiền lệ này cho thấy phải xác định rõ hướng nào được giữ, lấy từ đâu và vì sao chúng có thể có ích cho quá trình học tiếp theo.

### 2.3. Chọn cách học hiện tại và chọn thông tin để giữ lại

LiteLoRA học quyết định dùng lại hoặc bổ sung adapter. Trong phần giới hạn, các tác giả nêu rõ giả định rằng adapter dư thừa tại thời điểm bị loại đã được những adapter trước đó thay thế đủ tốt cho cả các nhiệm vụ về sau.[^13] Đây là một giả định mạnh khi dữ liệu bị xóa sau mỗi bước. Nếu một hệ học được cách giải nhiệm vụ hiện tại bằng các hướng cũ, bản thân lời giải đó cho ta ít thông tin về những hướng khác mà dữ liệu hiện tại có thể đã cung cấp.

Có thể xét giá trị của thông tin cần giữ ngay từ bước cập nhật đầu tiên. LoRA-FA cố định ma trận chiếu xuống và chỉ học ma trận chiếu lên.[^14] LoRA-GA khai thác gradient ban đầu để xấp xỉ cập nhật khi tinh chỉnh toàn bộ trọng số.[^15] LoRA-One phân tích mối liên hệ giữa không gian kỳ dị của gradient này và các hướng mà LoRA học được.[^16] Việc dùng gradient của một phần dữ liệu để đánh giá một bước học trên phần khác cũng đã có tiền lệ trong nghiên cứu về học trọng số mẫu.[^17] Vấn đề ở đây là cách dùng những công cụ đó để phân biệt lợi ích của lịch sử với lợi ích vốn có của một phép khởi tạo tốt từ dữ liệu đích.

## 3. Khoảng trống nghiên cứu

Hãy xét một mô hình đã phân biệt tốt nhận xét tích cực và tiêu cực. Một nhánh từng học phân loại nhị phân có thể sinh sai tên nhãn khi được yêu cầu chấm từ một đến năm sao. Đánh giá trực tiếp sẽ phạt sai lệch đó, ngay cả khi một số đặc trưng của nhánh giúp học thang điểm mới. Ngược lại, nhánh có thể sinh đúng định dạng và đạt điểm ban đầu cao, nhưng ít bổ sung cho một mô hình nền vốn đã học thang điểm ấy dễ dàng. Độ chính xác trực tiếp của nguồn và mức cải thiện sau thích nghi trả lời hai câu hỏi khác nhau.

Ngay cả khi đã biết nên dùng gì để giải nhiệm vụ hiện tại, quyết định lưu lại gì vẫn chưa được xác định. Ví dụ, nếu mô hình dùng được hướng phân biệt cảm xúc cũ để học Yelp, lưu riêng lời giải đã chọn có thể bỏ qua một hướng nhạy với khác biệt giữa hai đánh giá cùng tích cực. Hướng này có thể có ích cho Amazon. Sự tồn tại và giá trị của hướng như vậy trong mạng thực là giả thuyết. Việc hai bộ dữ liệu cùng sử dụng năm mức chỉ giúp xây dựng ví dụ, chưa xác định cơ chế.

**Câu hỏi về duy trì năng lực.** Khi các nhánh đã học đều bất biến, sự cạnh tranh với những nhánh đến sau làm thay đổi chất lượng trả lời trên các nhiệm vụ cũ đến mức nào? Phần lợi ích học được nhờ lịch sử có còn khi hệ thống tự chọn nhánh?

**Câu hỏi về tiếp thu tri thức.** Có thể xác định những hướng cũ giúp học tốt hơn một cập nhật cùng hạng chỉ dùng dữ liệu hiện tại hay không? Nếu một hướng mới không được chọn, liệu lưu lại hướng ấy có giúp mô hình học các nhiệm vụ tiếp theo?

## 4. Bằng chứng và nhận định cơ sở

### 4.1. Hiệu năng cuối chuỗi có thể che khuất chuyển giao âm

Bảng 1 đặt cạnh nhau các đại lượng được báo cáo trong cùng một nghiên cứu, trên cùng LLaMA-2-13B. PFD lấy kết quả huấn luyện LoRA riêng cho từng nhiệm vụ làm mốc FWT. Điểm cao hơn ở cuối chuỗi có thể đi kèm với lợi ích thấp hơn ngay sau khi học.

**Bảng 1.** Điểm cuối chuỗi (AP), mức quên so với đỉnh (F.Ra) và chuyển giao sau thích nghi (FWT) trên LLaMA-2-13B. Số liệu trích từ bảng 3 của Cheng và cộng sự.[^18]

| Benchmark | Phương pháp | AP ↑ | F.Ra ↓ | FWT ↑ |
|---|---|---:|---:|---:|
| Long Sequence | SAPT-LoRA | 82,32 | 1,98 | +0,78 |
| Long Sequence | PFD-L2 | 84,75 | 0,39 | −0,98 |
| SuperNI | SAPT-LoRA | 56,95 | 1,39 | +0,81 |
| SuperNI | PFD-L2 | 56,47 | 0,27 | +0,05 |

Trên Long Sequence, PFD-L2 hơn SAPT-LoRA 2,43 điểm cuối chuỗi nhưng kém mốc học riêng 0,98 điểm khi vừa học xong từng nhiệm vụ, tính trung bình. Các phương pháp khác nhau về cách cập nhật và quyền sử dụng dữ liệu. Không thể quy chênh lệch cho riêng bộ định tuyến. Kết quả đủ để bác bỏ suy luận rằng AP cao và ít quên tất yếu dẫn đến chuyển giao dương.

Trong một đối chứng khác, GeoRoute báo cáo trên T5-Large rằng cấp đúng mã nhiệm vụ chỉ cải thiện khoảng 0,4 điểm sau mười epoch, trung bình trên hai cấu hình. Cùng bài, ở hạng 16, phương án tách riêng và phương án chia sẻ đều đạt 82,3 điểm cuối chuỗi, trong khi FWT lần lượt là 0 và +0,4.[^19] Trên TRACE, Any-SSR báo cáo BWT xấp xỉ 0 ở cả hai thứ tự học trên LLaMA-2-7B-Chat.[^20] Các kết quả này giới hạn sức thuyết phục của việc chỉ tối ưu thêm độ chính xác định tuyến. Chúng chưa cho biết liệu một cơ chế chuyển giao cụ thể có giúp học tốt hơn hay không.

### 4.2. Một hướng có thể hữu ích dù đầu ra cũ không còn phù hợp

Tại một tầng tuyến tính, nhánh LoRA đọc một số tổ hợp của trạng thái đầu vào rồi biến chúng thành một hiệu chỉnh cho đầu ra của tầng. Nếu hai nhiệm vụ dùng chung phép đọc nhưng cần hiệu chỉnh khác nhau, sao chép cả nhánh sẽ mang theo tác động không còn phù hợp. Giữ phép đọc và học lại tác động lên đầu ra cho phép hai nhiệm vụ sử dụng cùng thông tin theo những cách khác nhau. Đây là một giả thuyết về phép biến đổi bên trong mạng. Một hướng ở một tầng không được mặc định là một kỹ năng hay một khái niệm ngôn ngữ.

Từ góc nhìn này, một tiêu chí có vẻ tự nhiên là ưu tiên những hướng cũ giải thích được phần lớn gradient của nhiệm vụ hiện tại. Tuy nhiên, nếu chỉ quan tâm tới độ lớn gradient trên chính các mẫu dùng để tìm hướng, ta luôn có thể đạt ít nhất cùng mức đó bằng cách tự do chọn các hướng tốt nhất từ gradient hiện tại. Lợi thế có thể xuất hiện khi một hướng của lịch sử ít nhạy với nhiễu trên tập dùng để chọn hướng và vẫn có ích trên những ví dụ khác.

### 4.3. Lời giải được chọn có thể ngăn bộ nhớ tiếp nhận hướng mới

Giả sử mỗi nhiệm vụ được cấp tám hướng và bộ nhớ chỉ tích lũy các hướng mà nhánh cuối cùng sử dụng. Nếu sáu hướng đã thuộc không gian cũ, nhánh này bổ sung được nhiều nhất hai chiều độc lập. Nếu dùng lại cả tám, không gian không thể mở rộng dù dữ liệu mới cung cấp tín hiệu theo những hướng khác. Ma trận đầu ra của nhánh vẫn học được tham số mới. Giới hạn trên chỉ áp dụng cho phần không gian đầu vào mà các nhiệm vụ sau được phép mượn.

Quan sát này cho thấy một hệ ưu tiên tái sử dụng có thể tự giới hạn nguồn chuyển giao của mình. Khi dữ liệu còn sẵn, ta có thể giữ lại những hướng của phương án học riêng vốn đã được tính để so sánh. Liệu phần đó chứa tín hiệu hữu ích hay chỉ tích lũy nhiễu là vấn đề thực nghiệm.

## 5. Ý tưởng chính

Chúng tôi tách thông tin cần để **trả lời lại** một nhiệm vụ khỏi thông tin có thể giúp **học tiếp**. Để trả lời lại, mỗi nhiệm vụ giữ một nhánh hoàn chỉnh có thể gọi độc lập. Để học tiếp, hệ thống lưu các hướng rút ra từ tín hiệu giám sát của từng nhiệm vụ tại cùng mô hình nền. Một nhiệm vụ có thể sử dụng nhiều hướng cũ khi học mà vẫn đóng góp hướng khác cho bộ nhớ này.

Khi một nhiệm vụ đến, chúng tôi tạo hai loại phương án có cùng số chiều. Phương án tham chiếu tự chọn mọi hướng từ dữ liệu hiện tại. Các phương án còn lại dành một phần số chiều cho những hướng đã xuất hiện trong lịch sử. Tất cả bắt đầu với cùng phân phối dự đoán của mô hình nền. Tiêu chuẩn lựa chọn là mức giảm tổn thất dự kiến trên những ví dụ khác sau một bước học. Khi kết thúc, hệ thống lưu nhánh đã huấn luyện để suy luận và dùng phương án tham chiếu để cập nhật bộ nhớ chuyển giao.

## 6. Đóng góp đề xuất

**Về khả năng duy trì nhiệm vụ cũ,** chúng tôi xác định phần suy giảm phát sinh khi các nhánh mới tham gia cạnh tranh. Bằng cách thay riêng nhánh đích, ta đo được phần lợi ích chuyển giao còn đến được người dùng và tách nó khỏi thay đổi do các nhánh được gọi nhầm. Bộ định tuyến được giữ cố định theo nghiên cứu trước.

**Về khả năng học nhiệm vụ mới,** chúng tôi đề xuất chọn số hướng mượn từ lịch sử bằng lợi ích dự kiến trên một phần dữ liệu đích tách riêng, so với một cập nhật cùng hạng có toàn quyền chọn hướng từ đích. So sánh này giữ nguyên hàm khởi đầu và số tham số được học, đồng thời cho phép bỏ qua lịch sử mà không phải chạy lần lượt từng nhánh cũ.

**Về tích lũy tri thức,** đối tượng được chuyển giao là hướng của gradient ban đầu tại mô hình nền. Hướng này được giữ ngay cả khi nó vắng mặt trong trọng số cuối của nhánh nguồn. Chúng tôi chỉ ra giới hạn tăng chiều khi chỉ lưu hướng đã dùng và xây dựng một trường hợp mà việc giữ phương án độc lập làm thay đổi quyết định học ở bước sau. Tần suất và lợi ích trên LLM vẫn cần được đo.

## 7. Phương pháp

### 7.1. Trạng thái được lưu và đường suy luận

Xét mô hình ngôn ngữ tự hồi quy có trọng số nền cố định. Với mỗi phép chiếu truy vấn và giá trị trong các tầng tự chú ý, ký hiệu $W$ là ma trận nền có $d$ chiều vào và $m$ chiều ra. Để gọn, chúng tôi bỏ chỉ số tầng khi xét một ma trận. Trên nhiệm vụ $t$, phép biến đổi áp dụng cho trạng thái $h$ là

$$ W h + B_t V_t^{⊤} h . $$

Ma trận $V_t$ có $r$ cột trực chuẩn trong không gian đầu vào. Ma trận $B_t$ có $m$ hàng và $r$ cột, được khởi tạo bằng không. Trong giai đoạn tối ưu, chỉ $B_t$ được học. Hệ số tỉ lệ LoRA được hấp thụ vào ma trận này. Đầu sinh từ vựng của mô hình nền được giữ nguyên. Phép học lại đầu ra ở đây diễn ra trong từng tầng, nhờ vậy cùng một thiết kế áp dụng cho sinh nhãn, văn bản và mã nguồn.

Ngoài hai ma trận riêng cho mỗi nhiệm vụ, hệ lưu một cơ sở trực chuẩn $H$ cho mỗi phép chiếu, ban đầu rỗng. Các cột của $H$ biểu diễn không gian có thể mượn ở bước học kế tiếp. Sau khi chọn $V_t$, hệ lưu bản sao của ma trận này theo tọa độ gốc của tầng. Thay đổi $H$ về sau không thể thay đổi kết quả của nhánh đã lưu. Bộ nhớ $H$ chỉ được đọc khi học.

### 7.2. Nhận diện nhiệm vụ khi không có mã định danh

Chúng tôi dùng quy tắc phần dư của GeoRoute làm bộ định tuyến chung cho mọi phương án.[^21] Với mỗi yêu cầu, chạy mô hình nền khi tất cả LoRA đều tắt và lấy trung bình trạng thái các token không đệm tại tầng nằm ở ba phần tư chiều sâu, làm tròn xuống. Chỉ phần yêu cầu được đưa vào phép tính. Với mặt nạ nhân quả, có thể lấy các trạng thái này ngay trong lượt tính gradient ban đầu nếu đánh dấu đúng ranh giới token và tắt dropout.

Với mỗi nhiệm vụ, lấy tối đa 1.000 yêu cầu huấn luyện theo hoán vị cố định, lưu tâm và tối đa 32 hướng chính có giá trị kỳ dị khác không của ma trận đã trừ tâm. Tại thời điểm suy luận, trừ từng tâm khỏi biểu diễn yêu cầu rồi tính bình phương độ dài phần còn lại sau khi chiếu bỏ các hướng chính tương ứng. Chọn nhiệm vụ có phần dư nhỏ nhất, ưu tiên nhiệm vụ đến trước nếu hòa. Kích hoạt đúng một nhánh trong suốt quá trình sinh. Không điều chỉnh lại tâm, các hướng chính hay điểm của ứng viên cũ khi nhiệm vụ mới xuất hiện.

Bộ định tuyến được phép đọc chỉ dẫn mà người dùng thực sự cung cấp. Hệ không thêm tên dataset, số thứ tự nhiệm vụ, nhãn nguồn hay tiêu đề do trình nạp dữ liệu tạo ra. Nếu dữ liệu phát hành chứa trường định danh tường minh, cần phân biệt kết quả theo giao thức gốc với điều kiện không có trường đó. Câu lệnh cố định vẫn có thể tiết lộ nguồn dù không ghi tên. Vì vậy, nhận diện đúng nguồn chỉ được diễn giải là khả năng truy xuất trong phân phối yêu cầu đang xét.

### 7.3. Tín hiệu học tại cùng một mô hình nền

Chia dữ liệu huấn luyện hiện tại thành hai phần gần bằng nhau $S$ và $Q$ theo một hoán vị ấn định trước. Giữ các ví dụ cùng tài liệu gốc trong một phần nếu có mã nhóm. Không dùng tập phát triển hay tập kiểm tra chính thức để dựng hoặc chọn hướng. Khi dữ liệu chỉ có một nhóm độc lập, dùng phương án học riêng.

Trên mỗi ví dụ, lấy trung bình âm log xác suất của các token trả lời, gồm token kết thúc, với tiền tố đáp án đúng. Sau đó lấy trung bình đều qua ví dụ. Bằng cách đó, câu trả lời dài không được tăng trọng số chỉ vì có nhiều token. Tính hai gradient $G_S$ và $G_Q$ theo từng trọng số nền $W$ tại cùng điểm, không cập nhật $W$ và tắt dropout. Không bật bất kỳ expert cũ nào. Đây là gradient theo ma trận hiệu dụng của tầng, không phải gradient theo ma trận chiếu xuống của một LoRA có đầu ra đang bằng không.

Trong mô hình nhân quả, các token chỉ dẫn có thể ảnh hưởng đến gradient qua attention dù chỉ tính tổn thất trên câu trả lời. Hai tập mẫu tách rời vẫn có thể cùng dùng một khuôn lệnh hoặc cùng quy ước về từ ngữ trong đáp án. Phép chia này kiểm tra khả năng lặp lại của tín hiệu giữa các ví dụ cùng nhiệm vụ. Nó không loại bỏ thiên lệch do khuôn lệnh.

### 7.4. Các phương án cùng hạng

Chọn trước hạng $r$ cho mỗi phép chiếu. Số nguyên $k$ từ 0 đến $r$ quy định số hướng ưu tiên mượn ở mỗi phép chiếu. Dùng cùng $k$ cho tất cả các tầng. Mọi phương án được dựng chỉ từ $S$ và bộ nhớ trước bước hiện tại. Phần $Q$ không tham gia xây dựng hướng.

**Phương án học riêng.** Gọi $V(0)$ là $r$ vector kỳ dị phải đầu tiên của $G_S$. Trong mọi ma trận có $r$ cột trực chuẩn, lựa chọn này cực đại hóa tổng bình phương độ lớn của gradient sau chiếu. Nó cho phép mô hình hiện tại chọn cả những hướng tình cờ trùng với lịch sử, dù không được đọc lịch sử.

**Phương án mượn hướng.** Với $k$ dương, phân rã ma trận nhỏ hơn $G_S H$. Lấy $k$ vector kỳ dị phải dẫn đầu có giá trị kỳ dị khác không, rồi nhân bên trái với $H$ để đưa chúng về không gian đầu vào gốc. Gọi ma trận thu được là $U$. Như vậy $U$ chọn trong toàn bộ không gian lịch sử những hướng mang gradient đích lớn nhất. Nếu có ít hơn $k$ hướng hữu hiệu, lấy tất cả các hướng này.

**Bổ sung các hướng còn lại.** Loại khỏi $G_S$ phần đã được giải thích bởi $U$. Từ phần dư, lấy các vector kỳ dị phải dẫn đầu để điền đủ $r$ cột. Bằng ký hiệu ma trận, nếu $j$ là số cột thực tế của $U$, ta có

$$ V(k) = [ U , R_{r−j}(G_S (I − U U^{⊤})) ] . $$

Ở đây $R_p$ lấy $p$ vector kỳ dị phải dẫn đầu trong phần trực giao với $U$. Nếu thiếu hạng hoặc có các giá trị kỳ dị bằng nhau tại ngưỡng cắt, dùng phép chiếu lần lượt các trục tọa độ gốc vào phần không gian còn được phép chọn và trực chuẩn hóa. Để hai cơ sở của cùng một không gian cho cùng tọa độ khi chạy AdamW, chuẩn hóa lại cơ sở cuối bằng quy tắc chiếu các trục gốc theo thứ tự cố định. Thao tác này giữ nguyên phép chiếu và số chiều được mượn trong bước dựng phương án.

Phần bổ sung được phép nằm trong những hướng cũ còn lại. Buộc nó vuông góc với toàn bộ lịch sử sẽ làm yếu đối chứng học riêng. Vì vậy $k$ là mức ràng buộc khi lựa chọn, không phải phép đếm số kỹ năng đã chuyển giao. Nếu bộ nhớ rỗng hoặc đã phủ toàn bộ không gian đầu vào, dùng trực tiếp phương án học riêng tại phép chiếu đó.

### 7.5. Chọn mức kế thừa bằng tác dụng của một bước học

Với $V$ cố định và $B$ ban đầu bằng không, gradient theo $B$ trên $S$ bằng $G_S V$. Một bước hạ gradient với tốc độ $η$ làm trọng số hiệu dụng thay đổi một lượng

$$ δW = −η G_S V V^{⊤} . $$

Ở bậc nhất, tổn thất trên $Q$ giảm theo tích vô hướng giữa bước học này sau khi đổi dấu và gradient trên $Q$. Tính điểm cho cả mô hình bằng cách cộng đóng góp của từng phép chiếu $ℓ$.

$$ J(k) = ∑_{ℓ} ⟨ G_{Q,ℓ} V_{ℓ}(k) , G_{S,ℓ} V_{ℓ}(k) ⟩_F . $$

Tích vô hướng Frobenius trong biểu thức trên là tổng tích của các phần tử tương ứng. Khi hai phần dữ liệu đòi hỏi hiệu chỉnh ngược chiều, đóng góp mang dấu âm. Với một bước đủ nhỏ và tổn thất khả vi hai lần quanh điểm đang xét, phần giảm tổn thất bằng $η J(k)$ cộng sai số bậc hai theo $η$. Điều này theo trực tiếp từ khai triển Taylor và đẳng thức chuyển phép nhân với $V$ sang vế còn lại của tích vô hướng.

Chọn $k$ có điểm cao nhất và ưu tiên $k$ nhỏ nhất khi hòa. Chỉ chấp nhận một lựa chọn có sử dụng lịch sử khi điểm của nó dương và cao hơn $J(0)$. Nếu mọi điểm đều không dương, quay về học riêng và bỏ bước hạ gradient thử. Tại nhiệm vụ đầu, chỉ có phương án học riêng. Mọi lựa chọn dùng chung hai lần tính gradient trên hai phần dữ liệu. Số lần chạy mô hình không tăng theo số nhánh cũ.

**Vì sao cần phần dữ liệu thứ hai?** Nếu dùng lại $S$ thay cho $Q$, mỗi số hạng trở thành tổng bình phương gradient sau chiếu. Theo tính chất cực đại ở mục 7.4, phương án học riêng luôn đạt điểm ít nhất bằng mọi phương án bị ràng buộc. Quy tắc phá hòa sẽ luôn chọn nó. Do đó, phép so sánh giữa hai phần dữ liệu là điều kiện để cơ chế này có thể phát hiện lợi ích của lịch sử. Ngược lại, tách dữ liệu cũng có thể khiến phương án lịch sử thắng do nhiễu lấy mẫu.

**Dự đoán của cơ chế.** Với một phương án đã cố định từ $S$ và lịch sử, nếu $Q$ độc lập và cùng phân phối với $S$, kỳ vọng của điểm trên $Q$ bằng tích vô hướng tương ứng với gradient tổng thể của nhiệm vụ. Điều này theo tính tuyến tính của tích vô hướng, với điều kiện gradient có kỳ vọng hữu hạn và có thể đổi thứ tự đạo hàm và kỳ vọng. Khi hai gradient thực nghiệm gần trùng nhau, lợi thế dự kiến của việc mượn hướng giảm. Dự đoán này liên quan đến bước học đầu tiên. Nó không bảo đảm phương án có điểm lớn nhất cũng khái quát tốt nhất sau khi chọn giữa nhiều ứng viên.

### 7.6. Học nhánh mới và ghi bộ nhớ

Sau khi chọn phương án, cố định các ma trận $V_t$. Nếu điểm được chọn dương, thực hiện một bước hạ gradient trên $S$ như ở mục 7.5 bằng đúng các gradient đã tính. Tiếp tục tối ưu các ma trận $B_t$ bằng AdamW trên toàn bộ dữ liệu hiện tại, bắt đầu với trạng thái tối ưu mới. Tốc độ bước đầu, lịch tối ưu và số lần đọc dữ liệu giống nhau ở hai nhánh so sánh. Nếu không thể tách nhóm, dựng hướng học riêng từ toàn bộ dữ liệu và bắt đầu trực tiếp bằng AdamW. Phần $Q$ nay có thể dùng để học vì quyết định chọn hướng đã đóng lại. Chỉ tập kiểm tra độc lập mới đánh giá chất lượng cuối cùng.

Đóng băng nhánh vừa học. Với mỗi phép chiếu, cập nhật bộ nhớ bằng một cơ sở trực chuẩn của không gian sinh bởi $H$ trước đó và các cột của $V(0)$. Trong thực hiện, chỉ cần trực chuẩn hóa phần nằm ngoài $H$ và nối các cột độc lập. Ma trận $V(0)$ đã được tính tại mô hình nền trước khi đọc lịch sử. Nó mô tả một đề xuất cập nhật từ giám sát của nhiệm vụ này, không phải trọng số của một expert được huấn luyện độc lập đến hội tụ.

Việc ghi luôn diễn ra sau quyết định chọn hướng. Nếu ghi trước, phương án học riêng đã nằm trong kho mà hệ thống dùng để đánh giá lợi ích lịch sử. Ràng buộc theo thời gian sẽ bị phá vỡ ngay trong việc xây dựng đối chứng. Sau khi ghi, xóa gradient, các phương án tạm và mọi mẫu hiện tại. Mỗi nhiệm vụ chỉ tạo một địa chỉ suy luận. Cách ghi này còn cho phép tách ảnh hưởng của tập nhiệm vụ đã gặp khỏi ảnh hưởng của thứ tự trong tập ấy (Phụ lục A).

## 8. Phân tích cơ chế

### 8.1. Điều gì được bảo toàn khi thêm một nhiệm vụ?

Ký hiệu $O_i$ là điểm trên nhiệm vụ $i$ khi ép hệ thống gọi đúng nhánh của nó. Gọi $A_{s,i}$ là điểm trên cùng tập đánh giá sau khi đã học đến bước $s$, với bộ định tuyến thực. Điểm cao hơn là tốt hơn. Đặt $C_{s,i}$ bằng chênh lệch giữa $O_i$ và $A_{s,i}$. Chênh lệch có dấu vì nhánh khác đôi khi có thể trả lời đúng một câu mà nhánh được chỉ định làm sai.

**Mệnh đề 1.** Nếu mô hình nền, từng nhánh đã lưu, cách tạo yêu cầu và quy tắc giải mã xác định đều bất biến, mức giảm điểm từ khi học xong nhiệm vụ đến một bước sau bằng thay đổi trong chênh lệch do định tuyến.

$$ A_{i,i} − A_{s,i} = C_{s,i} − C_{i,i} . $$

**Lập luận.** Đường suy luận khi cấp đúng mã nhiệm vụ không đọc bộ nhớ chuyển giao và không phụ thuộc các nhánh được thêm về sau. Vì vậy $O_i$ giống nhau ở hai thời điểm và triệt tiêu khi lấy hiệu. Với quy tắc ở mục 7.2, một yêu cầu chỉ đổi nhánh sau một bước nếu chính ứng viên mới thắng trên yêu cầu ấy. Nếu hệ đã chọn sai từ ban đầu và vẫn cho cùng câu trả lời, sai sót đó không đóng góp vào mức quên vừa đo.

Một bộ định tuyến có thể nhận đúng 98 trong 100 câu nhưng chuyển sai cả hai câu duy nhất mà việc học từ lịch sử giúp trả lời đúng. Nếu chuyển sai hai câu khác, toàn bộ lợi ích ấy có thể còn nguyên. Vì vậy, chúng tôi cố định bộ định tuyến, lần lượt thay riêng nhánh đích và các nhánh còn lại để đo phần lợi ích đến từ từng nhóm. Phụ lục B trình bày phép tách và điều kiện để diễn giải kết quả.

### 8.2. Vì sao không chỉ lưu những hướng đã dùng?

**Mệnh đề 2.** Xét một tầng với bộ nhớ cũ có số chiều $p$. Nếu lưu các hướng của nhánh được chọn, trong đó $j$ chiều được chọn từ bộ nhớ, số chiều sau khi ghi không vượt quá $p+r−j$. Nếu ghi phương án học riêng, số chiều tăng đúng bằng hạng của phần $V(0)$ nằm ngoài bộ nhớ cũ.

**Lập luận.** Chiếu mọi cột cần ghi lên phần trực giao với bộ nhớ. Chỉ hạng của phần còn lại làm tăng số chiều. Trong trường hợp thứ nhất, có thể chọn một cơ sở mà $j$ cột đầu có ảnh chiếu bằng không. Trong trường hợp thứ hai, các cột được dựng độc lập với quyết định sử dụng lại, nên không có ràng buộc tương ứng. Điều này không hàm ý cách ghi thứ hai luôn tăng hạng nhiều hơn hay thêm chiều luôn có ích.

**Ví dụ minh họa.** Xét một lớp có ba đầu vào, một đầu ra và hạng một. Bộ nhớ ban đầu chỉ chứa trục thứ nhất. Trên nhiệm vụ hiện tại, giả sử gradient trên hai phần dữ liệu lần lượt là $(1,2,0)$ và $(1,−1,0)$. Hướng học riêng nằm dọc theo gradient thứ nhất. Điểm của nó là $1−2=−1$, trong khi chiếu lên trục thứ nhất cho điểm $1$. Hệ chọn dùng lại trục thứ nhất. Nếu chỉ lưu hướng đã dùng, bộ nhớ không đổi. Nếu ghi hướng riêng, bộ nhớ nay phủ mặt phẳng của hai trục đầu.

Ở nhiệm vụ kế tiếp, giả sử hai gradient là $(0,1,2)$ và $(0,1,−1)$. Với bộ nhớ cũ chỉ có trục thứ nhất, phép chiếu của gradient đầu bằng không và hệ quay về học riêng với điểm $−1$. Với bộ nhớ đã mở rộng, hệ chọn trục thứ hai có điểm $1$. Ví dụ chỉ xét điểm của một bước học.

### 8.3. Chi phí và giới hạn của phép xấp xỉ

Với một phép chiếu kích thước $m$ nhân $d$, mỗi nhiệm vụ lưu $r(m+d)$ hệ số cho nhánh suy luận. Bộ nhớ chuyển giao cần thêm $dp$ hệ số, với $p$ không vượt quá giá trị nhỏ hơn giữa $d$ và tổng hạng các đề xuất đã ghi. Cần cộng riêng tâm và cơ sở định tuyến của từng nhiệm vụ. Tổng bộ nhớ vẫn tăng tuyến tính theo số nhánh. Khi bộ nhớ phủ toàn bộ không gian đầu vào, ràng buộc lịch sử mất tác dụng và tiêu chuẩn quay về học riêng. Một kho rộng hơn có thể làm giảm tính chọn lọc trước khi bão hòa.

Hai gradient được tính trên hai phần rời nhau, tổng cộng một lượt qua dữ liệu huấn luyện ở mô hình nền. Chi phí này bổ sung vào huấn luyện thông thường. Việc không cập nhật trọng số nền không loại bỏ chi phí tính gradient theo các phép chiếu. Nếu lưu cả hai ma trận gradient đầy đủ, riêng mỗi phép chiếu cần thêm $2md$ phần tử tạm thời. Có thể chuyển gradient sang bộ nhớ máy chủ và xử lý từng tầng. Phải tính cả chi phí truyền dữ liệu, phân rã ma trận và xét tối đa $r+1$ ứng viên. Khi suy luận, hệ cần một lượt đọc yêu cầu đến tầng định tuyến rồi chạy nhánh đã chọn từ đầu nếu các tầng trước đó cũng được thích nghi.

Điểm $J$ mô tả một bước hạ gradient nhỏ. Nó không dự báo chính xác quỹ đạo AdamW, không tính độ cong ở các bước lớn và không bảo đảm cải thiện thước đo sinh. Việc tối đa hóa qua nhiều ứng viên còn làm ước lượng trên $Q$ dễ lạc quan. Một phương án có thể thắng vì nhiễu của phép chia, vì quy ước đầu ra chung, hoặc vì tập hướng bất kỳ có cùng số chiều cũng giúp điều chuẩn.

## 9. Phạm vi kiểm chứng và giới hạn diễn giải

### 9.1. Hai hiệu ứng cần được nhận diện độc lập

Để tách lợi ích của việc **đọc lịch sử**, đối chứng gần nhất có cùng bộ định tuyến, cùng phép tính gradient, cùng hạng, cùng bước đầu và cùng số tham số học, nhưng buộc dùng $V(0)$ ở mọi nhiệm vụ. So sánh này cần đi cùng LoRA học độc lập cả hai thừa số. Cần cho phép một đối chứng khác dựng hướng từ gradient gộp trên toàn bộ dữ liệu hiện tại. Nếu lịch sử chỉ giúp khi phương án học riêng bị giới hạn ở nửa tập, lợi ích quan sát được có thể đến từ cách chia mẫu. Một bộ nhớ ngẫu nhiên cùng số chiều và ngân sách lựa chọn giúp kiểm tra tác dụng của việc đơn thuần giới hạn không gian tìm kiếm.

Để tách lợi ích của việc **ghi hướng chưa dùng**, giữ nguyên toàn bộ lịch sử đến lúc vừa chọn xong nhánh cho một nhiệm vụ. Một bản sao ghi $V(0)$, bản kia ghi $V_t$. Nhánh dùng để trả lời nhiệm vụ này phải giống hệt ở cả hai bản. Chênh lệch chỉ được phép xuất hiện khi học các nhiệm vụ sau. Vì hai cách ghi có thể tăng số chiều khác nhau, cần so thêm với việc điền số chiều thiếu bằng các hướng ngẫu nhiên trực giao có cùng chi phí lưu. Nếu bổ sung ngẫu nhiên cũng đạt lợi ích tương tự, lời giải thích bằng nội dung giám sát của những hướng đã bỏ qua sẽ yếu đi.

Để khẳng định lợi ích có tính tích lũy, còn cần so với bộ nhớ chỉ chứa nhiệm vụ đầu tiên. Một nguồn phụ trợ mạnh có thể giúp nhiều đích mà không cần tiếp nhận thêm gì trong cả chuỗi. Trong trường hợp ấy, chỉ có bằng chứng về lợi ích của nguồn đầu tiên.

### 9.2. Bằng chứng phù hợp với bài toán LLM

TRACE là trường hợp trọng tâm vì yêu cầu cùng một hệ sinh các loại đầu ra khác nhau, từ nhãn và câu trả lời số đến tóm tắt, mã nguồn và văn bản đơn giản hóa.[^22] Long Sequence cung cấp các nhóm nhiệm vụ có quan hệ về phân loại và suy luận.[^23] Biến thể SuperNI gồm 15 nhiệm vụ theo giao thức SAPT bổ sung các dạng đầu ra khác.[^24] Mỗi chuỗi phải được xét theo đúng cách chia dữ liệu, thứ tự, thước đo và cách giải mã của giao thức được viện dẫn. Đặc biệt, thay sinh tự do bằng một đầu phân loại biết trước tập nhãn làm thay đổi điều kiện tiếp cận thông tin.

Chỉ dẫn có hai vai trò. Nó mô tả công việc cần thực hiện và đôi khi nhận diện gần như duy nhất nguồn dữ liệu. Giữ nguyên chỉ dẫn hợp lệ ở phép đánh giá chính. Khi dữ liệu tách rõ chỉ dẫn và nội dung, việc đo khả năng nhận diện chỉ từ chỉ dẫn cho biết khuôn lệnh tiết lộ nguồn đến đâu. Nếu chỉ dẫn đã đủ để nhận diện nguồn, điểm định tuyến cao không chứng minh hệ hiểu nội dung sâu hơn. Cũng không thể suy ra sự bất biến trước cách diễn đạt khác từ một benchmark chỉ có một khuôn yêu cầu. Khi đánh giá chuyển giao, cần giữ yêu cầu, token đích và bộ định tuyến giống nhau giữa các phương án.

Rủi ro tương tự tồn tại ở bộ nhớ gradient. Nếu lợi ích chỉ xuất hiện giữa các nhiệm vụ có chung từ nhãn, kết quả phù hợp với việc học quy ước đầu ra. Nếu lợi ích chỉ xuất hiện ở vài cặp phân loại cảm xúc, phạm vi kết luận giới hạn ở các cặp đó. Để phân biệt giám sát nguồn với đặc trưng bề mặt, có thể tạo một đối chứng bên trong thuật toán bằng cách phá ghép cặp đầu vào và đích chỉ khi tính bản ghi nguồn, giữ nguyên nhánh phục vụ suy luận và bài toán đánh giá. Đây là can thiệp chẩn đoán. Nó cũng có thể thay đổi độ lớn gradient, nên cần đọc cùng đối chứng số chiều và hướng ngẫu nhiên.

### 9.3. Điều kiện bác bỏ và sử dụng có trách nhiệm

Nếu lợi ích của việc đọc lịch sử biến mất trước đối chứng học riêng đủ mạnh, chưa có căn cứ quy tiến bộ cho chuyển giao. Nếu lợi ích khi cấp đúng ID bị triệt tiêu khi hệ tự định tuyến, phương pháp chưa đạt mục tiêu ở cấp hệ thống. Nếu lưu những hướng chưa dùng không cải thiện nhiệm vụ về sau ở cùng chi phí, nên giữ cách lưu đơn giản hơn. Không có chính sách chỉ quan sát quá khứ nào bảo đảm một hướng cụ thể sẽ hữu ích trên mọi chuỗi tương lai.

Việc xóa mẫu thô không bảo đảm quyền riêng tư cho các hướng suy ra từ gradient. Với ít mẫu, thống kê có thể phản ánh mạnh từng ví dụ. Các ma trận lưu phải được quản lý như tham số học từ dữ liệu nguồn. Ngoài ra, thiết lập hiện tại giả định mọi yêu cầu đều thuộc nhiệm vụ đã học. Hệ chưa có cơ chế đáng tin cậy để từ chối yêu cầu ngoài tập đó.

## 10. Kết luận

Chúng tôi đề xuất giữ cố định nhánh trả lời từng nhiệm vụ và chuyển giao qua một bộ nhớ độc lập với lựa chọn nhánh. Giá trị của bộ nhớ phụ thuộc vào việc các hướng đã lưu có giúp học tốt hơn ở cùng ngân sách hay không. Lợi ích ấy cần được duy trì khi mô hình tự định tuyến các yêu cầu cũ và mới.

## Phụ lục A. Ảnh hưởng của thứ tự các nhiệm vụ trước

**Tính chất.** Cố định dữ liệu và cách chia mẫu của từng nhiệm vụ. Nếu không cắt giảm bộ nhớ, việc hoán vị các nhiệm vụ đứng trước một nhiệm vụ đích vẫn giữ nguyên không gian để học đích đó. Kết quả này giả định số học chính xác.

Mỗi nguồn đề xuất $V(0)$ từ dữ liệu riêng tại cùng một mô hình nền. Sau mỗi lần ghi, bộ nhớ sinh ra tổng các không gian đã đề xuất. Phép cộng không gian con có tính giao hoán và kết hợp. Trực chuẩn hóa có thể làm đổi cơ sở nhưng vẫn giữ nguyên phép chiếu lên không gian tổng.

Với quy tắc xử lý hòa theo tọa độ gốc, các phương án ở mục 7.4 và điểm số ở đích chỉ phụ thuộc vào không gian tổng và dữ liệu đích. Do đó phương án thắng giống nhau. Nếu ghi hướng đã dùng, mỗi nguồn lại phụ thuộc lịch sử trước nó và lập luận này không còn áp dụng.

Điểm cuối chuỗi vẫn có thể thay đổi. Đảo thứ tự IMDb và Yelp trước Amazon giữ nguyên không gian để học Amazon nhưng có thể làm thay đổi nhánh phục vụ Yelp. Thứ tự cũng ảnh hưởng cách phân xử khi hai nhánh có cùng điểm định tuyến.

## Phụ lục B. Bao nhiêu lợi ích chuyển giao còn được sử dụng?

Tính chuyển giao trung bình trên các nhiệm vụ sau nhiệm vụ đầu bằng cách so điểm vừa học khi cấp đúng ID với điểm học riêng. Báo riêng hiệu khi tự định tuyến ở thời điểm vừa học và cuối chuỗi. Khi đối chiếu tài liệu, cần khớp mẫu số và mốc đo mức quên vì điểm đỉnh có thể cao hơn điểm lúc vừa học.

**Thay riêng nhánh đích.** Sau bước $s$, xét hai hệ dùng cùng bộ định tuyến. Hệ thứ nhất học riêng mọi nhiệm vụ. Tạo hệ trung gian bằng cách chỉ thay nhánh $i$ của hệ này bằng nhánh đã học với lịch sử. Hệ thứ hai dùng tất cả các nhánh đã học với lịch sử. Trên tập kiểm tra của $i$, hiệu điểm từ hệ thứ nhất sang hệ trung gian đo tác động của riêng nhánh đích khi hệ tự định tuyến. Hiệu từ hệ trung gian sang hệ thứ hai đo tác động của các nhánh khác khi chúng nhận yêu cầu của $i$. Tổng hai hiệu bằng mức cải thiện thực tế.

Với điểm trung bình theo câu, hiệu thứ nhất bằng tổng mức cải thiện khi cấp đúng ID trên **những câu còn được chuyển đúng**, chia cho số câu của toàn tập. Mỗi lần thêm nhánh, tập này chỉ có thể thu hẹp theo mục 7.2. Phần lợi ích mất đi bằng tổng mức cải thiện có dấu trên các câu vừa chuyển khỏi nhánh đích, với cùng mẫu số. Nếu các câu ấy từng bị ảnh hưởng xấu bởi chuyển giao, hiệu thứ nhất có thể tăng. Vì vậy, giảm độ chính xác định tuyến chưa xác định được chiều thay đổi của lợi ích chuyển giao.

Với thước đo trên cả tập, chấm lại ba hệ theo quy tắc gốc. Tổng hai hiệu vẫn đúng, nhưng từng hiệu có thể phụ thuộc thứ tự thay nhánh. Chỉ thay nhánh khi đánh giá và luôn giấu ID với bộ định tuyến.

[^1]: Edward J. Hu và cộng sự, “[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685),” ICLR 2022, mục 4.
[^2]: Zhicheng Wang và cộng sự, “[Rehearsal-free Continual Language Learning via Efficient Parameter Isolation](https://aclanthology.org/2023.acl-long.612/),” ACL 2023, mục 3.
[^3]: Kai Tong và cộng sự, “[Any-SSR: How Recursive Least Squares Works in Continual Learning of Large Language Model](https://openaccess.thecvf.com/content/ICCV2025/papers/Tong_Any-SSR_How_Recursive_Least_Squares_Works_in_Continual_Learning_of_ICCV_2025_paper.pdf),” ICCV 2025, mục 3.
[^4]: Reza Rahimi Azghan và cộng sự, “[Latent-LoRA: Compact Latent-Space Adapters with Gradient-Free Routing for Continual Learning](https://aclanthology.org/2026.findings-emnlp.1390/),” Findings of EMNLP 2026, mục 3.
[^5]: Yazan Alshoibi và Naeemullah Khan, “[Task Identity Lives in a Subspace: Parameter-Free Routing and Geometry-Managed Expert Allocation for Continual Learning of Language Models](https://arxiv.org/html/2612.34486v1),” bản thảo arXiv:2612.34486, 2026, mục 3.1–3.4.
[^6]: Mingyang Wang và cộng sự, “[Rehearsal-Free Modular and Compositional Continual Learning for Language Models](https://aclanthology.org/2024.naacl-short.39/),” NAACL 2024, mục 4 và 7.1.
[^7]: Weixiang Zhao và cộng sự, “[SAPT: A Shared Attention Framework for Parameter-Efficient Continual Learning of Large Language Models](https://aclanthology.org/2024.acl-long.625/),” ACL 2024, mục 4–5.
[^8]: Xin Cheng và cộng sự, “[Exploiting Presentative Feature Distributions for Parameter-Efficient Continual Learning of Large Language Models](https://proceedings.mlr.press/v267/cheng25j.html),” ICML 2025, mục 3.
[^9]: Sen Lin và cộng sự, “[TRGP: Trust Region Gradient Projection for Continual Learning](https://arxiv.org/abs/2202.02931),” ICLR 2022, mục 3.
[^10]: Lingfeng He và cộng sự, “[Task-Driven Subspace Decomposition for Knowledge Sharing and Isolation in LoRA-based Continual Learning](https://proceedings.mlr.press/v306/he26f.html),” ICML 2026, mục 3.
[^11]: Zeyan Li và cộng sự, “[New LoRA Skills Should Read but Never Write](https://arxiv.org/abs/2609.31600),” bản thảo arXiv:2609.31600, 2026.
[^12]: Debabrata Mandal, Zhihan Peng và Praneeth Chakravarthula, “[COLORS: Continual Learning with Consolidated Orthogonal LoRA Subspaces](https://arxiv.org/html/2612.17876v1),” bản thảo arXiv:2612.17876, 2026, mục 2.3.
[^13]: Tanguy Dieudonné và cộng sự, “[When One Adapter Speaks for Many: Discovering Low-Rank Redundancy in Continual Fine-Tuning](https://arxiv.org/pdf/2606.28117),” bản thảo arXiv:2606.28117, 2026, phụ lục A.1.
[^14]: Longteng Zhang và cộng sự, “[LoRA-FA: Efficient and Effective Low Rank Representation Fine-tuning](https://arxiv.org/abs/2308.03303),” arXiv:2308.03303.
[^15]: Shaowen Wang, Linxi Yu và Jian Li, “[LoRA-GA: Low-Rank Adaptation with Gradient Approximation](https://arxiv.org/abs/2407.05000),” arXiv:2407.05000, 2024.
[^16]: Yuanhe Zhang, Fanghui Liu và Yudong Chen, “[LoRA-One: One-Step Full Gradient Could Suffice for Fine-Tuning Large Language Models, Provably and Efficiently](https://proceedings.mlr.press/v267/zhang25ax.html),” ICML 2025.
[^17]: Mengye Ren và cộng sự, “[Learning to Reweight Examples for Robust Deep Learning](https://proceedings.mlr.press/v80/ren18a.html),” ICML 2018, mục 3.
[^18]: Cheng và cộng sự, “[Exploiting Presentative Feature Distributions](https://raw.githubusercontent.com/mlresearch/v267/main/assets/cheng25j/cheng25j.pdf#page=7),” bảng 3 và phần định nghĩa thước đo.
[^19]: Alshoibi và Khan, “[Task Identity Lives in a Subspace](https://arxiv.org/html/2612.34486v1),” mục 4.5 và bảng 10.
[^20]: Tong và cộng sự, “[Any-SSR](https://openaccess.thecvf.com/content/ICCV2025/papers/Tong_Any-SSR_How_Recursive_Least_Squares_Works_in_Continual_Learning_of_ICCV_2025_paper.pdf#page=7),” bảng 2. BWT trung bình xấp xỉ 0 vẫn có thể che khuất các thay đổi trái chiều.
[^21]: Alshoibi và Khan, “[Task Identity Lives in a Subspace](https://arxiv.org/html/2612.34486v1),” phương trình 1–2. Chúng tôi chỉ kế thừa quy tắc định tuyến.
[^22]: Xiao Wang và cộng sự, “[TRACE: A Comprehensive Benchmark for Continual Learning in Large Language Models](https://arxiv.org/abs/2310.06762),” arXiv:2310.06762, 2023, phần mô tả tám nhiệm vụ.
[^23]: Anastasia Razdaibiedina và cộng sự, “[Progressive Prompts: Continual Learning for Language Models](https://arxiv.org/pdf/2301.12314),” ICLR 2023, bảng 2–3. Xem thêm Xiao Wang và cộng sự, “Orthogonal Subspace Learning for Language Model Continual Learning,” Findings of EMNLP 2023, bảng 7.
[^24]: Zhao và cộng sự, “[SAPT](https://aclanthology.org/2024.acl-long.625.pdf),” mục 5 và phụ lục về các nhiệm vụ SuperNI.

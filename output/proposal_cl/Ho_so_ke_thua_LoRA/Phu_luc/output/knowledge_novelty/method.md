# Khi nào một task mới cần hướng LoRA mới?

**Đề xuất nghiên cứu.** Xác định phần nào của cập nhật LoRA có thể dùng lại sau khi đã cho phép mô hình học lại cách phối hợp các hướng cũ. Đo riêng xem phần được dùng lại có thực sự đến từ lịch sử học hay có thể thay bằng một cấu trúc sẵn có. Chỉ lưu phiên bản nhỏ nhất đạt mục tiêu chất lượng đã chọn.

**Phạm vi.** Đây là một thiết kế cho LoRA kèm kiểm tra bằng mô hình tuyến tính. Chưa có kết quả Transformer, chưa chứng minh tính mới tuyệt đối, chưa giải quyết việc giới hạn tổng bộ nhớ khi số task tiến tới vô hạn.

## 1. Ba phát biểu cần phân biệt

1. **Task mới.** Đợt dữ liệu được gắn một định danh khác, có thể khác miền, format hoặc phân bố. Chỉ thay đổi cách chia stream cũng có thể tạo ra task mới.
2. **Cần học cách dùng cái cũ.** Một cấu hình chỉ dùng các hướng đã lưu đạt chất lượng mục tiêu sau khi học cách kết nối chúng. Cách kết nối cũng là thông tin mới và phải tính chi phí lưu.
3. **Cần thêm hướng biểu diễn.** Với cùng dữ liệu, rank, backbone và ngân sách tối ưu, các phương án bị giới hạn trong những hướng cũ thua rõ phương án được mở một hoặc cả hai phía. Đây là nhu cầu tương đối với họ mô hình đã kiểm tra. Không suy ra LLM hoàn toàn thiếu một khái niệm hay sự kiện.

Có sự bất đối xứng trong bằng chứng. Tìm được một cấu hình cũ đạt mục tiêu là bằng chứng về tính đủ. Tìm không ra chỉ nói lên giới hạn của phép tìm kiếm. Với một lớp tuyến tính có thể tối ưu toàn cục cho loss đã chọn. Với LLM phi tuyến cần chấp nhận kết luận “chưa phân biệt được”.

## 2. Một cơ chế và một tiêu chuẩn lựa chọn

Với mỗi lớp được gắn LoRA, lấy một adapter cũ làm mốc. Viết cập nhật thật sự của adapter dưới dạng

**ΔW = U C Vᵀ**

V là cơ sở trực chuẩn cho không gian hàng của cập nhật, tức những hướng đầu vào mà nhánh LoRA có thể phản ứng. U là cơ sở trực chuẩn cho không gian cột, tức các hướng mà nhánh có thể cộng vào đầu ra của lớp. C nối hai phía. Dùng SVD gọn trên cập nhật, tính qua QR của hai thừa số để tránh tạo ma trận lớn. Gộp hệ số scaling của LoRA vào C. Xét rank thật của cập nhật. Nếu rank thật nhỏ hơn rank danh nghĩa, báo riêng và so ở cùng rank hữu hiệu khi kiểm tra cơ chế.

Hai cách phân tích BA bằng nhau có thể có A và B rất khác. Các không gian của ΔW không thay đổi khi luân chuyển tọa độ bên trong. Không gán một “kỹ năng” cho từng cột riêng lẻ. Một cột của U cũng không tương ứng trực tiếp với một nhãn hay một khái niệm ngôn ngữ trong Transformer.

### Huấn luyện cho một task

1. Tách dữ liệu hiện tại thành fit, validation và audit độc lập. Với bộ dữ liệu trong repo chỉ dùng train.json cho kiểm tra thăm dò. Tách nhóm nếu các câu dùng chung passage hoặc nguồn.
2. Đo router đang chạy. Trên fit, kiểm tra backbone và các expert cũ riêng rẽ, không sửa trọng số. Chọn một expert cũ làm mốc bằng điểm trên một phần fit dành cho so sánh. Đánh giá lại trên validation. Nếu chỉ chọn expert cũ đã đủ thì có thể chỉ cần thêm một đường định tuyến. Chọn theo nhãn đúng của từng câu là oracle chỉ dùng cho phân tích.
3. Cố định cùng một phân công router giữa các nhánh. Tất cả nhánh thích nghi bắt đầu từ đúng cùng hàm của adapter mốc. Ở bản đầu, áp dụng cùng một lựa chọn trên tất cả các lớp để tránh hàng chục quyết định theo layer. Dùng cùng loss gốc của task, cùng dữ liệu, số lần nhìn dữ liệu và ngân sách tìm siêu tham số. So thêm ở cùng FLOPs.
4. Chọn phương án ít byte bổ sung nhất mà điểm validation nằm trong mức sai khác chấp nhận được so với phương án tốt nhất. Công bố đường đánh đổi theo mức chấp nhận, cùng điểm trên audit chưa dùng để chọn. Có thể đảo bài toán, tối đa hóa điểm dưới một giới hạn byte có thật. Không cần một hệ số phạt riêng cho từng thành phần.
5. Lưu các thừa số thay đổi cùng ID tham chiếu bất biến tới các cơ sở đã có. Chỉ sau bước chọn mới đăng ký route mới nếu cần. Khi inference, router lấy một phiên bản, có thể biên dịch về LoRA rank r thông thường. Mọi chi phí tìm kiếm, huấn luyện thử và tạo khóa đều phải báo cáo.

| Phương án | Cập nhật ở một lớp | Tham số mới khi rank r | 1.024 × 1.024, r = 8 |
|---|---|---:|---:|
| Giữ nguyên | U C₀ Vᵀ | 0 | 0 |
| Đổi kết nối | U C Vᵀ | r² | 64 |
| Mở phía đầu vào | U A | r × d_in | 8.192 |
| Mở phía đầu ra | B Vᵀ | d_out × r | 8.192 |
| Mở cả hai | B A | r × (d_in + d_out) | 16.384 |

Khởi tạo tương ứng bằng C₀, C₀ Vᵀ, U C₀ và hai thừa số cân bằng từ SVD của ΔW cũ. Các số trong bảng giả sử cơ sở cũ đã lưu ở dạng trực chuẩn, chưa gồm khóa và metadata. Nếu lấy một adapter con làm mốc cho lần sau, lưu cơ sở dùng chung bất biến hoặc tái dựng từ các tham chiếu. Không tính các bản sao đã materialize vào lợi ích nén. Một phương án mở cả hai từ khởi tạo LoRA chuẩn là đối chứng thêm để phát hiện ảnh hưởng của khởi tạo từ task cũ.

**Ví dụ cần thiết cho thí nghiệm.** Adapter cũ dùng tín hiệu 1 để kích hoạt hướng ra 1, tín hiệu 2 để kích hoạt hướng ra 2. Task mới đòi bắt chéo hai quan hệ. Router có thể không tìm thấy một expert cũ nào làm đúng. C vẫn có thể học hoán đổi. Nếu buộc tạo LoRA riêng khi expert cũ sai, ta đã đánh đồng việc thiếu ánh xạ với thiếu hướng.

### Giới hạn của một adapter mốc

Một adapter duy nhất giữ chi phí cho mỗi ứng viên nhỏ và thuận tiện để tách hai phía. Nó có thể bỏ sót nghiệm phối hợp nhiều adapter. Trước khi kết luận phải mở hướng mới, làm một đối chứng mạnh hơn trên các chuỗi ngắn. Gộp cơ sở theo từng phía của tất cả adapter cũ, giữ rank đầu ra r, học hai ma trận tọa độ trong hai không gian gộp. Nếu đối chứng này đạt mục tiêu thì lỗi do chọn mốc hoặc do thiếu phối hợp liên expert. Báo chi phí lưu tọa độ thật. Khi không gian gộp gần đầy, chỉ riêng việc nằm trong không gian gộp không còn hàm ý nén hay chuyển giao.

### Khi nào được kết luận?

| Quan sát trên phần độc lập | Kết luận được phép |
|---|---|
| Router kém, một expert cũ cố định tốt | Có nghiệm dùng nguyên expert. Cần kiểm tra lại truy cập từ input thật |
| Không expert đơn nào đủ, C đủ | Đã có các hướng cần thiết ở mốc, cần học ánh xạ mới |
| Mở đầu vào đủ, mở đầu ra và C đều thua | Có bằng chứng cần thêm tự do ở phía đọc tín hiệu |
| Mở đầu ra đủ, mở đầu vào và C đều thua | Có bằng chứng cần thêm tự do ở phía tác động lên lớp |
| Cả hai phương án một phía đều đủ | Có nhiều cách thích nghi. Không nhận diện duy nhất bên nào thiếu |
| Chỉ mở cả hai đủ | Từng ràng buộc một phía đều có giá trong thiết kế này |
| Mọi nhánh đều dở, sai số lớn hoặc thay seed đảo kết luận | Chưa xác định được. Có thể do dữ liệu, nhãn, tối ưu hoặc backbone |

Chất lượng “đủ” để dùng lại và chất lượng “đủ” cho ứng dụng là hai câu hỏi riêng. Nếu mọi phương án đều kém, chọn nhánh rẻ không chứng minh mô hình biết trả lời. Để công bố tính tương đương cần giới hạn không thua kém định trước và khoảng tin cậy ghép cặp trên audit. Việc không thấy khác biệt có ý nghĩa thống kê không chứng minh hai nhánh tương đương.

## 3. Đối chứng quyết định cho tuyên bố chuyển giao

Một nhánh rẻ đạt điểm cao có thể do bản thân cấu trúc bài toán dễ. Cần kiểm tra hai câu hỏi độc lập.

- **Có cần thêm hướng không?** Tháo từng ràng buộc rồi tối ưu lại những gì được phép thay đổi. Chỉ tắt một bên sau huấn luyện sẽ phóng đại mức cần thiết vì phần còn lại chưa được phép bù.
- **Có cần đúng lịch sử này không?** Thay phần được giữ bằng một đối chứng cùng rank, cùng số tham số học, cùng dữ liệu hiện tại. Thử cơ sở của task cũ đã xáo nhãn và đối chứng mạnh dùng cấu trúc công khai của bài toán hoặc chính backbone chưa qua CL. Xáo nhãn một mình có thể là đối chứng quá yếu.

Trong thí nghiệm LLM, nên thử cơ sở của trọng số backbone như LoRA-XS, một adapter đối chứng huấn luyện trên task không liên quan cùng ngân sách và thay đổi cách mã hóa đáp án. Nếu một adapter giữ lại chỉ giúp vì hai task dùng cùng format, báo đúng đó là chuyển giao format. Nếu một đối chứng không cần lịch sử đạt cùng điểm, chưa thể gán lợi ích cho tri thức đã tích lũy.

Đại lượng đáng báo cáo là số mẫu mới và số byte mới tối thiểu quan sát được để đạt **cùng một mức điểm tuyệt đối** có và không có lịch sử. Giữ nguyên các mức mục tiêu giữa các nhánh. Nếu chỉ quan sát vài mức dữ liệu, báo khoảng hoặc các điểm trên đường cong, không nội suy thành số mẫu tiết kiệm chính xác.

## 4. Những gì đã thử

### Kiểm tra tổng hợp

[probe.py](probe.py) tạo ánh xạ tuyến tính rank 2 giữa hai không gian 24 chiều. Biết trước năm trường hợp gồm đổi phân bố đầu vào nhưng giữ hàm, đổi kết nối, thay không gian đầu vào, thay không gian đầu ra, thay cả hai. Năm phương án trên năm seed cho 125 phép kiểm tra đúng với cấu trúc đã cài đặt. Đây là kiểm thử triển khai với dữ liệu không nhiễu, chưa chứng minh phân rã ý nghĩa trong LLM. Xem [synthetic.csv](synthetic.csv).

### Hai miền review thực

Dùng Amazon và Yelp của Long Sequence, cả hai chiều. Mỗi task có 5.000 mẫu trong train.json. Dùng 3.000 mẫu cho fit, 1.000 validation và 1.000 audit, chia phân tầng theo nhãn. Năm seed dùng lại một phần dữ liệu. Kiểm tra không trùng nguyên văn giữa hai miền và trong từng miền. Chưa loại trùng ngữ nghĩa. Xử lý text bằng HashingVectorizer 16.384 chiều. Nhãn là năm mức từ rất tiêu cực tới rất tích cực, mã hóa one-hot trừ trung bình. Mô hình tuyến tính rank 2, ridge hệ số 1 trên tổng bình phương sai số. Phía đầu ra chỉ có 5 chiều.

[anchored.py](anchored.py) dùng cùng một mốc W cũ cho penalty ridge của cả bốn họ mô hình. Ràng buộc rank trên ánh xạ cuối cùng. Nghiệm tối ưu toàn cục cho **loss huấn luyện bậc hai đã regularize** được kiểm tra bằng giá trị tối ưu và thêm phép so với QR/SVD độc lập trên ma trận nhỏ. Điều này không chứng minh tối ưu accuracy. Cách giải chỉ dành cho pilot. LLM dùng loss task gốc và huấn luyện lặp.

| Chuyển miền | Mẫu mới | Giữ nguyên | Đổi kết nối | Mở đầu vào | Mở đầu ra | Mở cả hai |
|---|---:|---:|---:|---:|---:|---:|
| Amazon → Yelp | 100 | 43,10 | 43,08 | 43,44 | 43,16 | 43,64 |
| Amazon → Yelp | 500 | 43,10 | 43,48 | 45,64 | 43,76 | 45,76 |
| Amazon → Yelp | 3.000 | 43,10 | 44,12 | 49,58 | 44,54 | 50,38 |
| Yelp → Amazon | 100 | 40,82 | 40,60 | 40,68 | 40,54 | 40,60 |
| Yelp → Amazon | 500 | 40,82 | 40,36 | 41,48 | 40,74 | 41,28 |
| Yelp → Amazon | 3.000 | 40,82 | 40,38 | 44,70 | 40,72 | 44,40 |

Đơn vị là accuracy % trung bình năm seed trên audit. Ở 3.000 mẫu, mở đầu vào thắng đổi kết nối ở cả năm seed trong cả hai chiều. Khoảng cách giữa mở đầu vào và mở cả hai còn thay đổi theo seed. Với ít dữ liệu, chưa thấy lợi ích mở hướng lớn. Không được hiểu là mô hình đã biết hết task mới. Kết quả đầy đủ trong [anchored.csv](anchored.csv).

### Thử thay lịch sử bằng cấu trúc của nhãn

[controls.py](controls.py) cố định phía đầu ra hai chiều, luôn học tự do phía đầu vào. Cách thứ nhất dùng cơ sở đầu ra học từ miền cũ. Cách thứ hai dùng cùng thuật toán với nhãn nguồn bị xáo. Cách thứ ba chỉ biết thứ tự 5 mức sao. Hai hướng là điểm số từ −2 đến 2 và bình phương của điểm số trừ trung bình. Không cần dữ liệu cũ để thiết kế hai hướng này.

| Amazon → Yelp | Mốc ridge | Cơ sở từ Amazon | Cơ sở xáo nhãn | Cơ sở theo thứ tự sao |
|---|---|---:|---:|---:|
| 100 mẫu | 0 | 35,14 | 26,84 | 35,32 |
| 100 mẫu | Bộ dự đoán cũ | 43,44 | 32,46 | 44,12 |
| 3.000 mẫu | 0 | 48,46 | 36,30 | 49,22 |
| 3.000 mẫu | Bộ dự đoán cũ | 49,58 | 36,82 | 49,80 |

So theo hàng để thấy việc thay cơ sở đầu ra. Khi dùng mốc 0, phương án theo thứ tự sao không truy cập lịch sử. Khi dùng mốc cũ, mọi phương án vẫn dùng lịch sử thông qua phép chiếu bộ dự đoán cũ vào không gian cho phép. So theo cột cuối để đo tác dụng của bộ dự đoán cũ khi cấu trúc đầu ra được giữ cố định. Lợi ích là +8,80 điểm khi có 100 mẫu và +0,58 khi có 3.000 mẫu. Bằng chứng mạnh hơn cho giá trị của lịch sử ở chế độ ít dữ liệu. Chưa có bằng chứng cơ sở đầu ra học từ Amazon tốt hơn cấu trúc thứ tự đã biết. Đây là đối chứng thăm dò được thêm sau khi xem kết quả đầu, cần xác nhận độc lập. Xem [controls.csv](controls.csv).

### Chi phí thật của cách chọn

[choose.py](choose.py) minh họa chọn ít tham số nhất trong khoảng 0, 1 hoặc 2 điểm phần trăm so với nhánh tốt nhất trên validation. Ở mức 1 điểm, với 100 mẫu, tám trên mười lượt giữ nguyên. Với 3.000 mẫu, tám lượt mở đầu vào và hai lượt mở cả hai. Accuracy audit trung bình tương ứng ở 3.000 mẫu là 47,22% so với 47,39% khi luôn mở cả hai. Tuy nhiên số tham số bổ sung trung bình vẫn bằng **99,98%** so với mở cả hai, do phía 16.384 chiều chiếm gần toàn bộ chi phí. Không thể dùng kết quả này để khẳng định tiết kiệm bộ nhớ trên LLM. Xem [selection.csv](selection.csv).

## 5. Phần có thể mới và điều kiện dừng

Các tiền lệ quan trọng gồm [Mendez & Eaton](https://lifelongml.seas.upenn.edu/papers/Mendez2021Lifelong.pdf) về thử giữ hoặc bỏ module, [LiteLoRA](https://arxiv.org/abs/2606.28117) về quyết định tuyển adapter, [LoRA-XS](https://arxiv.org/abs/2405.17604) về ma trận giữa hai cơ sở đóng băng, [Share](https://arxiv.org/abs/2602.06043) về không gian LoRA chung, [READ](https://arxiv.org/abs/2609.31600) về kết nối giữa các adapter và [Frozen Factor or Spectral Band?](https://arxiv.org/abs/2610.06621) về phía bị đóng băng. [Quantifying Elicitation of Latent Capabilities](https://papers.nips.cc/paper_files/paper/2025/hash/dd16e008534dc52fab72fdedad069d5c-Abstract-Conference.html) đã nghiên cứu lượng tham số để khai thác năng lực tiềm ẩn.

Giả thuyết hẹp cần kiểm chứng là có thể chọn phần nào của LoRA cần được lưu mới bằng cách cho từng nhánh học bù và kiểm tra phần tưởng như chuyển giao có thể bị thay thế bằng đối chứng không cần lịch sử hay không. Kết quả phải dự đoán được khi nào lịch sử giúp tiết kiệm dữ liệu hoặc tham số trên các chuyển đổi mới. Nếu chỉ là chọn một trong bốn cấu hình bằng validation, đóng góp thuật toán còn yếu.

**Thí nghiệm quyết định trên Transformer.** Giữ cùng router, thay độc lập miền đầu vào và format đầu ra, thêm tình huống chỉ thay ranh giới task. So với luôn mở một phía, luôn học C, LoRA riêng, LiteLoRA và cơ sở backbone. Thử ước lượng bằng một tập nhỏ rồi kiểm tra dự đoán trên dữ liệu lớn hơn. Báo accuracy task mới, accuracy cũ sau định tuyến, lỗi đúng→sai, byte thực bao gồm khóa và mã tọa độ, GPU giờ và thời gian suy luận. Nếu cùng một phía luôn thắng hoặc cơ sở công khai thay thế lịch sử ở mọi chế độ, không có lý do giữ bộ chọn phức tạp.

**Giới hạn tăng trưởng.** Cách này có thể giảm byte trung bình mỗi task, nhưng tệ nhất vẫn tăng tuyến tính. Ngay cả một C nhỏ hoặc một khóa mới cho mỗi task cũng tăng tuyến tính. Chưa có cơ chế loại bỏ hay hợp nhất dưới ngân sách cứng. Đóng băng adapter giữ nguyên hàm cũ khi được gọi, không bảo đảm router sẽ tiếp tục gọi nó.

## Tái lập

Từ thư mục sepia với Python 3, NumPy, SciPy và scikit-learn, chạy theo thứ tự sau. Cột test trong CSV chỉ phần audit tách từ train.json.

```sh
python3 output/knowledge_novelty/probe.py
python3 output/knowledge_novelty/anchored.py
python3 output/knowledge_novelty/controls.py
python3 output/knowledge_novelty/choose.py
```

[transfer.csv](transfer.csv) chứa phép thử với mốc ridge bằng 0. Các kết quả ở trên đều mang tính thăm dò. Không sử dụng test.json hoặc dev.json của benchmark, không thay đổi mã nguồn SigRoute.

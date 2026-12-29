# MSA có thể đóng góp gì cho SigRoute?

Đã đọc bản v2 ngày 7/11/2026 của [Cayco-Gajic và Pellegrino](https://arxiv.org/pdf/2603.28764v2). Các phần liên quan trực tiếp là §2, Hình 2–4, §3.1 Hình 5–6, §3.3 Hình 9, §4 và phụ lục A2.1, A3.5. Lập luận và thí nghiệm áp dụng cho SigRoute bên dưới là nhận định riêng.

## Khác nhau ở đại lượng cần biết

SigRoute giữ một bộ mã hóa chung, tính một vector cho từng câu rồi so truy vấn với phân phối theo task. MSA đặt cùng đầu vào vào hai hàm, chẳng hạn hai mạng hoặc hai tầng, và hỏi từng hàm biến đổi các hướng nhỏ trong đầu vào khác nhau thế nào. Ma trận được so là tích Jacobian chuyển vị với Jacobian, tính tại từng điểm. Khoảng cách lấy từ tỷ số hai trị riêng suy rộng cực trị, rồi tổng hợp qua miền đầu vào. Đây là đại lượng cục bộ theo hàm, khác với hiệp phương sai của một tập câu.

Hình 5–6 cho thấy cấu trúc nhìn từ các điểm biểu diễn có thể che khuất khác biệt về cách mạng xử lý đầu vào. Các ví dụ chính xét các chế độ học, hệ động lực và mô hình khuếch tán. Hình 9 dùng nội suy hai chiều trên bốn embedding văn bản để điều kiện hóa mô hình tạo ảnh. Quan hệ giữa hình học nội tại và kết quả đầu ra vẫn là câu hỏi mở trong §4. Paper không kiểm chứng định tuyến LoRA, continual learning hay tính bất biến với paraphrase.

## Vì sao không thay khoảng cách của SigRoute bằng MSA?

1. **Thiếu hai hàm khác nhau.** Với một encoder đóng băng và cùng điểm đầu vào, so encoder với chính nó trả về khoảng cách 0 ở mọi task. Lấy trung bình hình học trên hai tập dữ liệu khác nhau sẽ đặt một bài toán khác, cần xác định các hướng tương ứng trước. Dùng tỷ số phổ giữa hai covariance của hai task cũng không phải phép MSA trong bài.
2. **Cần đầu vào đối sánh.** Có thể so hai LoRA tại các câu hiện tại. Muốn làm điều đó cho từng query và mọi LoRA phải truy cập các hàm của nhiều expert. Chi phí này xung đột với mục tiêu gọi một expert. Khoảng cách nhỏ cũng không cho biết expert nào cho đáp án đúng.
3. **Không có trục ngôn ngữ liên tục sẵn có.** Nội suy hai vector token có thể đi qua những điểm không diễn dịch được thành câu. Đổi tọa độ trong cùng đa tạp khác với thay nghĩa của instruction. Với hàm rút về đúng một trục và metric dương, chỉ có một trị riêng nên khoảng cách theo Định nghĩa 2.1 bằng 0, dù hai mô hình phản ứng mạnh yếu khác nhau. Phép đo còn bỏ qua hệ số co giãn chung.
4. **Phản ví dụ thực dụng.** Hai expert có cùng encoder nhưng hoán đổi hai từ nhãn ở decoder. MSA ở encoder sẽ giống hệt dù cả hai có thể cho đáp án ngược nhau. Tương tự, một router có thể tạo biên phân tách đẹp từ một dòng nhận diện dataset mà không biết phải sinh loại đáp án nào.

## Giữ lại trực giác thực nghiệm

Kiểm tra cùng một văn bản dưới hai can thiệp có chủ đích. Đổi lời nhưng giữ yêu cầu để đo độ ổn định. Sau đó giữ phần nội dung, đổi yêu cầu đầu ra để đo độ nhạy cần thiết. Đo quyết định và đáp án thật. Đây là phép can thiệp rời rạc, không phải ước lượng Jacobian hoặc triển khai MSA.

- Thay riêng câu lệnh của router để phân biệt sai số chọn nhánh với việc expert không hiểu cách hỏi mới. Kiểm tra thêm khi **cả hai** nhận câu mới trước khi nói về ứng dụng thực tế. Dùng lại [phép so trước](../gap_audit/results.csv) cho bối cảnh.
- So các cặp có trùng tập nhãn. Một expert khác có thể trả lời đúng. Ghi riêng mất đúng, phục hồi và trả lời ngoài định dạng.
- Với yêu cầu đầu ra mới, một quyết định không đổi có thể là lỗi. Có thể đo cả hai câu đều đúng trên cùng review, thay vì chỉ đếm số lần chuyển.
- Nếu muốn làm MSA thật cho nghiên cứu tiếp, dùng một tập probe chung từ task hiện tại, so hai tầng hoặc hai LoRA ngoại tuyến. Đặt hai hướng độc lập, kiểm tra kết quả nội suy và độ suy biến của metric. Chỉ đi tiếp nếu MSA dự báo được chênh lệch chất lượng trên task chưa dùng để phát triển tốt hơn phép so trực tiếp trên vài câu có nhãn. Không đặt vào đường suy luận của bản ACL.

## Vị trí so với nghiên cứu đã có

| Nghiên cứu | Liên quan trực tiếp | Hệ quả cho SigRoute |
|---|---|---|
| [EPI, ACL 2023](https://aclanthology.org/2023.acl-long.612/) | Cô lập tham số và suy ra task từ biểu diễn | Phải có đối chứng tâm theo lớp với covariance chung khi có lớp. K-means không tự động là bản tái lập EPI |
| [PFD, ICML 2025](https://proceedings.mlr.press/v267/cheng25j.html) | Dùng phân phối đặc trưng trong continual learning | Khớp giao thức và ngân sách trước khi nói vượt baseline |
| [Latent-LoRA](https://arxiv.org/abs/2607.23837) | Định tuyến bằng hỗn hợp Gaussian trên embedding token trước encoder | Lấy trung bình token là mốc chi phí thấp bắt buộc. Không nên bán thành phát minh |
| [GeoRoute, 21/12/2026](https://arxiv.org/html/2612.34486v1) | §3.1–3.4 dùng không gian con riêng, điểm cũ bất biến và lựa chọn chia sẻ expert. Phụ lục về prompt bỏ tên task nhưng giữ instruction và lựa chọn đầu ra | Trùng nhiều với đóng góp ban đầu. Họ còn đo khoảng cách tới oracle. Cơ hội phân biệt là can thiệp có kiểm soát vào cách viết và yêu cầu, cùng ảnh hưởng tới dự đoán qua từng bước. So residual hạng 32 trên cùng feature chỉ là đối chứng công thức, cần chạy thêm đúng tầng 0,75L và ngân sách gốc để gọi là tái lập |
| [Beyond Routing Saturation](https://arxiv.org/abs/2608.01437) | Cảnh báo bão hòa routing trong bối cảnh đa phương thức | Nhận xét benchmark dễ tự nó chưa đủ mới. Phải chỉ ra nguồn tín hiệu và hậu quả lên đầu ra trong NLP |

Không so trực tiếp điểm giữa các paper nếu khác thứ tự, prompt, số epoch, LoRA, checkpoint, cách xử lý nhãn rỗng hoặc scorer. Không khẳng định là công trình đầu tiên có các phép can thiệp này.

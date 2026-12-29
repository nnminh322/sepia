# Thiết kế tiếp theo — học từ đối thủ làm đổi quyết định

## Quyết định

Giữ hai cách đọc trong một lượt encoder và baseline trung bình đều. Dùng [online.py](online.py) làm đối chứng học độ hữu dụng của ngữ cảnh. Không gọi gate này là giải pháp chống quên. Nó nhận cùng A,B cho một câu bất kể expert nào mới xuất hiện. Hai câu hỏi khác nhau là “ngữ cảnh thường hữu ích với câu này không?” và “bằng chứng ngữ cảnh có đủ để một đối thủ cụ thể lật quyết định đang đúng không?”. Chỉ câu thứ hai phụ thuộc trực tiếp vào thay đổi tập ứng viên.

Ví dụ minh họa. Khi người dùng nói “Đúng rồi”, câu hệ thống hỏi về đặt xe có thể là bằng chứng duy nhất về nhiệm vụ. Khi người dùng nói “Bây giờ tìm khách sạn ở đó”, cùng lịch sử về đặt xe vẫn cung cấp địa điểm nhưng không cho phép expert đặt xe thắng. Với định tuyến, vị trí là thông tin expert có thể cần sau khi được chọn. Router không cần xóa nó khỏi đầu vào của expert.

## Thử nghiệm phân biệt giả thuyết đã chạy trên SGD

**Đơn vị học là một lần thay đổi tập ứng viên đối với cùng câu.** Không yêu cầu lưu câu của task cũ. Khi học task y, câu có nhãn y là dữ liệu có thật. Một expert j đã tồn tại có thể được đưa ra rồi đưa vào lại để mô phỏng chính j đến sau y. Đây là đảo thứ tự giả định ở bước chấm điểm, không đảo thứ tự huấn luyện. Điều cần chứng minh là hiệu ứng này chuyển sang chiều thực khi y trở thành task cũ.

1. Dùng hai bộ điểm A,C leave-one-out như [online.py](online.py). Trên mỗi mẫu của y, tìm đối thủ j có khả năng thay đổi quyết định. Với một bộ điểm, j có tác động lên độ đúng top-1 khi j đứng đầu và y đứng nhì. Chỉ cần hai hạng đầu ở mỗi cách đọc. Nếu loại j mà y vẫn sai, không gán lỗi đó riêng cho j.
2. **So cùng câu, cùng j, cùng tập ứng viên trước khi thêm.** Đối chứng sạch nhất đòi hỏi cả A và C chọn y khi thiếu j. Sau khi thêm j, chỉ một cách đọc chuyển sang j. Nhãn 1 nếu C giữ được y, 0 nếu A giữ được y. Thí nghiệm này tập trung vào thiệt hại do một đối thủ. Loại các trường hợp cùng sai, cùng đúng và loại những mẫu đã sai từ trước. Có thể rất ít dữ liệu. Báo số mẫu đủ điều kiện theo task trước khi thử mô hình.
3. **Bằng chứng dính với đối thủ.** Khi A và C chọn hai người thắng khác nhau a và b, lấy hai khoảng cách điểm A(a)−A(b), C(b)−C(a). Tín hiệu có thể học thêm là biểu diễn phân biệt hai expert, cụ thể vector chênh lệch hai cột bộ phân loại của từng cách đọc nhân từng chiều với đầu vào tương ứng. Tổng các chiều chỉ là hai khoảng cách trên. Giữ từng chiều cho phép học vị trí nào trong biểu diễn đã làm đảo quyết định. Thứ tự luôn là người thắng A rồi người thắng C, không tiết lộ nhãn thật. Dùng một hồi quy tuyến tính chung, cùng mục tiêu như gate đã chạy. Pilot này fit lại từ các đặc trưng đã ghi nhận tại lúc học, chia cho căn trung bình bình phương độ dài hàng train. Có thể lưu moment thay thế, nhưng chưa triển khai streaming cho biến thể này. Nếu A và C chọn cùng expert, mọi phối hợp lồi đều chọn nó. Nếu khác, dùng trọng số dự đoán để trộn điểm của tất cả ID. Không cần quét các cặp, thêm mạng chọn tầng hay gán prior theo tên.
4. **Đánh giá riêng chiều chưa được nhìn thấy.** Trên câu test của task cũ, khóa hai bộ điểm cuối và so trước/sau khi cho phép từng expert đến sau thắng. Tính lại cặp a,b sau khi thêm. Do trọng số có thể đổi, báo riêng lỗi chuyển sang j, lỗi chuyển giữa hai ID cũ, ca được sửa và accuracy của chính j. Đối chứng fixed 0,5, gate A,B, chỉ hai margin và cùng feature đối thủ nhưng không lọc theo giả lập thêm. So trên cùng đầu ra backbone và cùng tập ID. Kiểm tra thêm thứ tự thực vì refit thay đổi điểm.
5. **Tiêu chí bác bỏ.** Nếu lọc còn quá ít mẫu, nếu thêm đặc trưng đối thủ chỉ bắt chước margin, nếu gain đến từ đánh đổi accuracy của task mới, hoặc nếu hiệu ứng không lặp trên một benchmark hội thoại độc lập thì bỏ claim. Đồng thời đo lỗi đầu ra của expert thật. Không được coi mọi sai ID là sai câu trả lời. Xác minh trường hợp cần ngữ cảnh xa hơn một cặp lượt trước khi chọn window mặc định.

Điểm dễ bị reviewer phản biện là điều kiện hai hạng đầu gần với hard-negative mining. Phải so cùng mô hình học trên mọi bất đồng và chứng minh chính điều kiện trước/sau giúp dự báo rủi ro ở task cũ. Không có bảo đảm ước lượng được thiệt hại của từng expert trên dữ liệu đã mất. Nếu hai phân phối cũ cho cùng thống kê nhưng đặt khối lượng khác nhau gần biên mới, rủi ro thực có thể khác. Phép giả lập chỉ có ý nghĩa nếu quan hệ giữa bằng chứng và tác động của đối thủ chuyển được giữa các task.

## Vị trí so với prior work

- [Discerning Relevant Context](https://aclanthology.org/N19-1057/), [CASA-NLU](https://aclanthology.org/D19-1127/) và [window-based intent classification](https://arxiv.org/abs/2411.06022) đã nghiên cứu chọn và kết hợp ngữ cảnh. Tách span và dùng cửa sổ ngắn là baseline.
- [EPI](https://aclanthology.org/2023.acl-long.612/) và [RanPAC](https://openreview.net/forum?id=aec58UfBzA) đặt nền cho nhận dạng task và classifier cập nhật từ đặc trưng đóng băng. [Little By Little](https://proceedings.mlr.press/v306/lu26au.html) cũng đã đặt vấn đề nhiễu khi expert tích lũy.
- [DAT](https://arxiv.org/abs/2503.23013) nghiên cứu trọng số theo query. [Ma et al.](https://arxiv.org/abs/2610.24341) phân tích khoảng trọng số tối ưu cho hybrid retrieval với WRRF. Hai bài khác miền và quy tắc chấm điểm, nhưng khiến claim chung về adaptive fusion hay interval yếu.
- Claim hẹp cần kiểm chứng là học hiệu ứng thêm một ứng viên bằng phép xóa/khôi phục ngay trên task hiện tại, rồi chuyển sang chiều task cũ đối diện đối thủ tương lai khi không còn mẫu cũ. Pilot bên dưới chưa ủng hộ claim này.

## Kết quả sau khi triển khai

[intervention.py](intervention.py) và [pivot_summary.py](pivot_summary.py) dùng cùng 100 cấu hình của [online.py](online.py). Kiểm tra số bất đồng trùng khớp ở từng cấu hình. Đọc [pivot.csv](pivot.csv). Việc chuẩn hóa norm đặc trưng theo train và penalty 1 dùng chung cho mọi biến thể pivot. Đây là tái dựng offline theo từng thời điểm, khác bản online chỉ lưu moment. Khi làm phép thử mở từ 8 lên 24 ứng viên, chấm lại cặp thắng ở mỗi tập, khóa tham số. Gate theo cặp có thể đổi trọng số và do đó thay đổi thứ hạng giữa các ID cũ. Cột lost ghi mọi mất mát đúng→sai, regained ghi chiều ngược lại. Chưa phân tách riêng ca đổi sang ID cũ khác.

| Encoder / penalty | Bất đồng → đủ điều kiện (trung bình) | Hai margin, mọi bất đồng | Hai margin, đã lọc | Từng chiều, đã lọc | Fixed |
|---|---:|---:|---:|---:|---:|
| T5 / 1 | 167 → 96 | 88,12 | 87,92 | 86,63 | 87,52 |
| T5 / 0,1 | 139 → 79 | 90,65 | 90,56 | 88,91 | 90,36 |
| MiniLM / 1 | 55 → 45 | 90,02 | 90,11 | 89,85 | 89,98 |
| MiniLM / 0,1 | 60 → 47 | 89,97 | 89,92 | 89,65 | 89,88 |

Điều kiện làm đảo quyết định không mang lại cải thiện ổn định so với cùng gate dùng mọi bất đồng. Trên T5 penalty 0,1, cột lost khi dùng đặc trưng từng chiều đã lọc là 9,90%, so với 5,00% của fixed. Một giả thuyết là quá ít bất đồng để ước lượng hàng nghìn hệ số. Chưa có ablation đủ để xác định nguyên nhân. **Bỏ biến thể này ở thời điểm hiện tại.** Câu hỏi còn lại là liệu một cơ chế có thể học từ phía task cũ sắp bị chiếm route, thay vì suy luận hoàn toàn từ phía task đang đến. Kiểm tra đầu tiên nên là đối chứng offline cho phép nhìn lại support cũ để đo dư địa của tín hiệu này, trước khi thiết kế bộ nhớ tóm tắt. Không dùng đối chứng đó như kết quả rehearsal-free.

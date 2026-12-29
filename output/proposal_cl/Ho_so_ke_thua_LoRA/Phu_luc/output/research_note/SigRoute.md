# Hướng sửa SigRoute khi số expert tăng dần

**Router có thể bỏ qua một expert dù tham số của expert ấy vẫn nguyên vẹn.** Trong học liên tục, mỗi nhiệm vụ có thể dùng một nhánh LoRA riêng, gọi là expert. Khi hệ thống học thêm nhiệm vụ, bộ định tuyến (router) phải chọn giữa nhiều expert hơn cho cùng một yêu cầu cũ.

## Khoảng trống nghiên cứu

Các phương pháp như [EPI](https://aclanthology.org/2023.acl-long.612/) và [GeoRoute](https://arxiv.org/html/2612.34486v1) dùng độ tương đồng giữa biểu diễn đầu vào và đặc trưng của từng nhiệm vụ để định tuyến. Trong hội thoại, một đầu vào có thể chứa bằng chứng cho hai nhiệm vụ khác nhau.

**Ví dụ.** Người dùng muốn đặt xe đến Đà Nẵng. Hệ thống hỏi “Anh xác nhận đặt xe chứ?” Nếu người dùng đáp “Đúng rồi”, lượt trước giúp xác định nhiệm vụ. Nếu họ nói “Tìm cho tôi khách sạn ở đó”, lịch sử vẫn cho biết địa điểm, nhưng yêu cầu hiện tại đã chuyển sang tìm khách sạn.

Giả sử hệ thống học tìm khách sạn trước, rồi mới thêm expert đặt xe. Câu “Tìm cho tôi khách sạn ở đó” từng được định tuyến đúng nay có thể chuyển sang expert đặt xe vì lịch sử nhắc đến xe. Một nhiệm vụ xuất hiện sớm trong hội thoại có thể được hệ thống học sau.

Độ chính xác cuối chuỗi không cho biết vì sao router chọn sai. Có thể nó đã sai từ đầu, đã thay đổi cách chấm điểm sau khi cập nhật, hoặc vẫn chấm điểm như cũ nhưng một expert mới đạt điểm cao hơn.

**Câu hỏi nghiên cứu.** Khi không lưu ví dụ cũ, làm thế nào để router dùng lịch sử khi cần hiểu yêu cầu hiện tại, đồng thời hạn chế việc expert mới giành mất những yêu cầu cũ mà router từng định tuyến đúng?

## Đóng góp về cách đo

Với cùng truy vấn của tám nhiệm vụ đầu, giữ nguyên điểm mà router cuối chuỗi gán cho từng expert. Lần đầu chỉ cho tám expert cũ được chọn. Lần sau cho cả 24 expert cạnh tranh. Mức giảm tỷ lệ chọn đúng đo riêng tác động của 16 đối thủ mới tại thời điểm đánh giá.

Trên [Schema-Guided Dialogue (SGD)](../access_v3/summary.csv), router học trực tuyến mất **5,35 điểm phần trăm với T5-Large** và **7,10 điểm với MiniLM** theo phép đo này. Muốn biết bao nhiêu lỗi định tuyến thực sự làm hỏng câu trả lời, cần đánh giá thêm đầu ra của các expert.

**Khó khăn khi học liên tục.** Sai sót có thể tích lũy qua nhiều nhiệm vụ, nhưng ở mỗi bước lại có rất ít ví dụ cho thấy đối thủ mới gây hại. Khi trộn đều điểm từ câu hiện tại và điểm từ toàn đoạn, [trung vị chỉ có hai mẫu cũ](../access_v3/risk_summary.csv) chuyển từ đúng sang sai mỗi lần thêm một expert ở các bước 9–24, ngay cả khi có thể xem lại toàn bộ tập học cũ.

## Đóng góp về phương pháp

**Tín hiệu học đến từ những lần hai cách đọc bất đồng.** Mỗi nhiệm vụ mới cung cấp ví dụ để cập nhật một quy tắc chung về mức độ nên dựa vào lịch sử.

**1. Đọc đầu vào ở hai phạm vi.** Bộ mã hóa đóng băng xử lý câu hiện tại và lượt trao đổi liền trước trong một lần chạy. Hai bộ phân loại tuyến tính chấm điểm từng expert. Một bộ lấy trung bình các biểu diễn ẩn tại câu hiện tại, bộ kia lấy trung bình trên toàn đoạn. Cả hai đều đã tiếp nhận ngữ cảnh.

**2. Tạo nhãn từ chính dữ liệu của nhiệm vụ mới.** Với mỗi mẫu, loại ảnh hưởng của mẫu đó khỏi hai bộ phân loại trước khi dự đoán. Gán nhãn 1 nếu chỉ cách đọc toàn đoạn đúng và 0 nếu chỉ cách đọc câu hiện tại đúng. Khi cả hai cùng đúng hoặc cùng sai, mẫu không cho biết nên ưu tiên bên nào.

**3. Cập nhật và chọn expert.** Một mô hình hồi quy tuyến tính dự đoán trọng số từ biểu diễn câu hiện tại và lượt trao đổi trước. Router dùng trọng số này để trộn hai bộ điểm rồi chọn expert có điểm cao nhất. [Bản trực tuyến](../access_v2/online.py) chỉ lưu thống kê tích lũy. Nó không chạy thử từng LoRA.

## Phương pháp đóng góp được bao nhiêu?

Trên SGD, mỗi ý định đại diện cho một nhiệm vụ. Thí nghiệm dùng 46 mẫu học và 48 mẫu kiểm tra mỗi ý định, với 5 lần lấy mẫu và 5 thứ tự học. Bảng ghi [tỷ lệ chọn đúng sau 24 nhiệm vụ](../access_v3/summary.csv) với hệ số phạt ridge 0,1 cho T5 và 1 cho MiniLM.

| Cách định tuyến | T5-Large | MiniLM |
|---|---:|---:|
| Chỉ đọc vị trí câu hiện tại | 77,17% | 87,34% |
| Trộn đều hai bộ điểm | 90,36% | 89,98% |
| Học trọng số trực tuyến | 91,12% | 90,12% |
| Học lại trọng số với toàn bộ mẫu cũ | 91,44% | 90,35% |

**Phần lớn mức tăng đến từ việc kết hợp hai cách đọc.** Học trọng số tăng thêm 0,76 điểm trên T5 và 0,14 điểm trên MiniLM so với trộn đều. Cho phép học lại từ mẫu cũ chỉ tăng thêm lần lượt 0,32 và 0,23 điểm so với học trực tuyến.

**Giới hạn của kết luận.** Trên T5, trộn đều chỉ mất 5,00 điểm khi thêm đối thủ, thấp hơn mức 5,35 của router học trọng số. Kết quả này cho thấy tăng độ chính xác cuối chuỗi và giữ khả năng truy cập expert cũ là hai mục tiêu cần đo riêng. Chưa đủ bằng chứng để tuyên bố router giảm quên ổn định. Thí nghiệm chưa đánh giá chuyển giao tri thức.

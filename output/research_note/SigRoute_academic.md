# Định tuyến theo ngữ cảnh trong học liên tục

## 1. Phát biểu bài toán

Với mỗi nhiệm vụ, hệ thống học một nhánh LoRA riêng (expert) rồi đóng băng nhánh đó. Khi học, bộ định tuyến (router) biết mã nhiệm vụ, chỉ có dữ liệu hiện tại và được giữ thống kê tích lũy. Khi suy luận, router phải chọn một expert từ yêu cầu hiện tại và lịch sử hội thoại, không có mã nhiệm vụ.

**Mục tiêu** là duy trì tỷ lệ chọn đúng expert cũ khi thêm nhiệm vụ, đồng thời nhận diện được nhiệm vụ mới. Đại lượng cần đo là độ chính xác định tuyến trên từng nhóm.

## 2. Các hướng tiếp cận liên quan

**Nhận diện nhiệm vụ.** EPI chọn tham số theo khoảng cách Mahalanobis tới tâm lớp.[^1] GeoRoute chọn không gian con phù hợp nhất với trạng thái ẩn và giữ nguyên điểm của các expert cũ khi thêm nhánh.[^2] Dù vậy, một nhánh mới vẫn có thể đứng đầu bảng điểm.

**Kiểm soát nhiễu.** GainLoRA điều tiết đóng góp của nhiều nhánh để giảm ảnh hưởng của nhánh mới lên nhiệm vụ cũ.[^3] Khi chỉ một nhánh được chọn, thay đổi rất nhỏ ở điểm số cũng có thể chuyển toàn bộ yêu cầu sang expert khác.

**Chọn ngữ cảnh.** Sharma và cộng sự nghiên cứu cách tìm phần lịch sử còn liên quan tới mục tiêu hội thoại.[^4] Trong học liên tục, chính lịch sử ấy còn có thể gợi ra một nhiệm vụ chỉ được bổ sung về sau.

## 3. Khoảng trống nghiên cứu

Sau khi hỏi đặt xe đến Đà Nẵng, người dùng nói “Tìm khách sạn ở đó”. Lịch sử cung cấp địa điểm và gợi cả nhiệm vụ đặt xe. Nếu hệ thống học tìm khách sạn trước rồi mới học đặt xe, truy vấn từng được định tuyến đúng có thể chuyển sang nhánh đặt xe.

Vấn đề còn bỏ ngỏ là mức độ cạnh tranh có tăng khi nhiệm vụ của expert mới xuất hiện trong lịch sử truy vấn cũ hay không. Để trả lời, cần tách ảnh hưởng của việc mở rộng tập expert khỏi thay đổi do cập nhật router, rồi kiểm soát mức độ dễ nhầm vốn có giữa từng cặp nhiệm vụ.

**Câu hỏi nghiên cứu.** Khi điểm của các expert cũ giữ nguyên, đối thủ gắn với lịch sử có làm mất nhiều lựa chọn đúng hơn đối thủ đối chứng không? Nếu có, làm sao khai thác ngữ cảnh hữu ích mà vẫn bảo vệ lựa chọn cũ khi không lưu dữ liệu quá khứ?

## 4. Nhận định thực nghiệm và bằng chứng

Chúng tôi dùng 24 ý định trong Schema-Guided Dialogue (SGD) làm mã nhiệm vụ.[^5] Tập kiểm tra có 1.152 lượt thuộc 1.014 hội thoại. Mỗi lượt có một ý định đích.

**4.1. Đối thủ gắn với lịch sử gây thêm lỗi khi gộp toàn đầu vào.** Với cùng ý định đích T, chọn hai nhóm có ý định đơn gần nhất trước T là A hoặc B. Giữ nguyên sáu ứng viên gồm T và năm ý định khác. Lần lượt thêm A hoặc B mà không đổi điểm cũ. Trên nhóm A → T, A là đối thủ gắn với lịch sử. Trên nhóm B → T, hai vai trò đảo lại. Chúng tôi lấy trung bình hai chiều để cân bằng danh tính đối thủ.

Trên [111 cặp đối thủ thuộc 22 ý định đích](../access_v1/matched.csv), khi dùng Mahalanobis với vector trung bình toàn đầu vào, đối thủ gắn với lịch sử làm mất thêm 8,96 điểm phần trăm trên T5-Large và 15,92 điểm trên MiniLM so với đối chứng. Khi chỉ lấy trung bình tại câu hiện tại sau mã hóa chung, chênh lệch còn −0,63 và +0,47 điểm. Thí nghiệm kiểm soát việc thêm ứng viên, còn lịch sử là dữ liệu quan sát.

**4.2. Mức độ hữu ích của lịch sử phụ thuộc vào yêu cầu.** Chúng tôi rút ngắn lịch sử còn một lượt trao đổi và dùng [bộ phân loại ridge](../access_v3/summary.csv). Mũi tên chỉ thay đổi về tỷ lệ chọn đúng khi chuyển từ lấy trung bình tại câu hiện tại sang lấy trung bình trên toàn đoạn. Hai cách dùng cùng kết quả mã hóa.

| Trạng thái của ý định đích | T5-Large | MiniLM |
|---|---:|---:|
| Chưa xuất hiện trong lịch sử, 599 lượt | 87,65% → 82,54% | 88,88% → 83,87% |
| Đã xuất hiện ở lượt trước, 553 lượt | 65,82% → 92,80% | 85,68% → 92,91% |

Đọc toàn đoạn làm giảm độ chính xác ở nhóm đầu và tăng ở nhóm sau. Hai nhóm có thành phần ý định khác nhau. Kết quả gợi ý nên điều chỉnh mức sử dụng ngữ cảnh theo đầu vào. Nhãn lịch sử chỉ phục vụ phân tích.

**4.3. Ít ví dụ trực tiếp cho từng đối thủ.** Khi trộn đều hai bộ điểm và lần lượt thêm các expert từ bước 9 đến 24, [trung vị chỉ có hai mẫu học cũ](../access_v3/risk_summary.csv) chuyển từ đúng sang sai mỗi bước trên cả hai mô hình. Ngay cả khi xem lại dữ liệu cũ, ta cũng có ít ví dụ để học riêng cho từng đối thủ.

## 5. Ý tưởng cốt lõi

Hai cách đọc có ưu thế khác nhau, còn lỗi do từng đối thủ lại thưa. Vì vậy, chúng tôi đề xuất **học một quy tắc chọn trọng số ngữ cảnh dùng chung cho mọi nhiệm vụ**. Trên mỗi mẫu mới, nếu hai cách đọc bất đồng và chỉ một bên chọn đúng, mã nhiệm vụ cho biết bên nào hữu ích hơn. Ta có thể tích lũy tín hiệu này ngay khi từng nhiệm vụ xuất hiện.

Giả thuyết là dấu hiệu cho thấy một yêu cầu cần lịch sử, chẳng hạn một lời xác nhận ngắn, có thể lặp lại giữa nhiều nhiệm vụ. Điểm yếu của giả thuyết này là cùng một yêu cầu có thể cần trọng số khác khi tập đối thủ thay đổi.

## 6. Đóng góp và phạm vi kết luận

**Về thực nghiệm.** Phép đo giữ cố định điểm số tách tác động của việc thêm ứng viên khỏi việc cập nhật router. Phép đối chứng đảo vai trò A và B kiểm tra riêng mối liên hệ giữa lỗi chọn expert và nội dung lịch sử.

**Về phương pháp.** Chúng tôi dùng bất đồng giữa hai cách đọc để tạo nhãn cho bộ điều chỉnh trọng số, không cần chú thích ngữ cảnh hay lưu mẫu cũ. So sánh với trộn đều cho biết lợi ích của việc học trọng số. So sánh với học lại trên toàn bộ dữ liệu cho biết lợi ích của việc cập nhật nhãn khi có thêm đối thủ.

## 7. Chi tiết phương pháp

**7.1. Biểu diễn và chấm điểm.** Bộ mã hóa đóng băng nhận câu hiện tại, tiếp theo là câu người dùng trước và phản hồi hệ thống liền sau. Trong một lần chạy, lấy ba vector trung bình đã chuẩn hóa theo độ dài L2 cho câu hiện tại, lượt trao đổi trước và toàn đoạn. Hai bộ phân loại ridge dùng vector thứ nhất và thứ ba để chấm điểm từng expert. Vector câu hiện tại đã tiếp nhận thông tin lịch sử qua cơ chế chú ý.

**7.2. Tạo nhãn.** Mỗi bộ phân loại cập nhật hai ma trận tích lũy, một cho quan hệ giữa các đặc trưng và một cho quan hệ giữa đặc trưng với nhãn. Với từng mẫu mới, dùng nghiệm loại một mẫu (leave-one-out) để dự đoán như thể mẫu đó chưa tham gia huấn luyện. Gán nhãn 1 nếu chỉ cách đọc toàn đoạn đúng, nhãn 0 nếu chỉ cách đọc câu hiện tại đúng. Bỏ qua hai trường hợp còn lại.

**7.3. Học và suy luận.** [Bộ hồi quy ridge](../access_v2/online.py) nhận vector câu hiện tại ghép với vector lượt trước và học dự đoán nhãn ở bước 7.2. Giới hạn đầu ra w trong đoạn [0, 1]. Router nhân điểm toàn đoạn với w, nhân điểm câu hiện tại với 1 − w, cộng lại rồi chọn expert có điểm cao nhất. Khi chưa có nhãn, đặt w = 0,5. Sau mỗi nhiệm vụ chỉ giữ thống kê tích lũy.

**7.4. Kiểm chứng giả thuyết.** Mỗi ý định có 46 mẫu học và 48 mẫu kiểm tra. Lấy trung bình trên 5 lần lấy mẫu và 5 thứ tự học. Hệ số phạt ridge là 0,1 với T5-Large và 1 với MiniLM cho hai bộ phân loại. Ở mỗi bước, bản đối chứng được truy cập toàn bộ mẫu cũ để tính lại nhãn theo mục 7.2.

| Tỷ lệ chọn đúng sau 24 nhiệm vụ | T5-Large | MiniLM |
|---|---:|---:|
| Trộn đều hai bộ điểm | 90,36% | 89,98% |
| Học trọng số trực tuyến | 91,12% | 90,12% |
| Học lại với toàn bộ mẫu cũ | 91,44% | 90,35% |

So với trộn đều, học trọng số tăng 0,76 điểm trên T5 và 0,14 điểm trên MiniLM. Tuy nhiên, khi giữ nguyên điểm cuối trên tám nhiệm vụ đầu rồi cho 16 expert sau cạnh tranh, tổn thất tăng từ 5,00 lên 5,35 điểm trên T5 và giảm từ 7,19 xuống 7,10 trên MiniLM. **Độ chính xác cuối chuỗi tăng nhưng mức mất truy cập chưa giảm nhất quán.** Đây là kết quả thăm dò trên SGD, chưa đo chất lượng câu trả lời hay chuyển giao tri thức.

[^1]: Zhicheng Wang et al., “[Rehearsal-free Continual Language Learning via Efficient Parameter Isolation](https://aclanthology.org/2023.acl-long.612/),” ACL 2023, §3.
[^2]: Yazan Alshoibi and Naeemullah Khan, “[Task Identity Lives in a Subspace](https://arxiv.org/abs/2612.34486),” arXiv:2612.34486, 2026, abstract.
[^3]: Yan-Shuo Liang, Jia-Rui Chen, and Wu-Jun Li, “[Gated Integration of Low-Rank Adaptation for Continual Learning of Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2025/hash/63692d8d567db671c700df5df912204a-Abstract-Conference.html),” NeurIPS 2025, §3.
[^4]: Sanuj Sharma, Prafulla Kumar Choubey, and Ruihong Huang, “[Improving Dialogue State Tracking by Discerning the Relevant Context](https://aclanthology.org/N19-1057/),” NAACL 2019, 576–581.
[^5]: Google Research, [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue), các phần train và test. Các phép đo định tuyến do nhóm thực hiện.

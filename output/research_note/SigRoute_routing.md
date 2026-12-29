# Định tuyến theo ngữ cảnh khi số nhiệm vụ tăng dần

## 1. Phát biểu bài toán

Chúng tôi xét hệ thống học lần lượt từng nhiệm vụ bằng một nhánh LoRA riêng (expert) trên mô hình nền cố định. Khi học xong một nhiệm vụ, hệ thống đóng băng nhánh tương ứng. Khi suy luận, hệ thống không biết mã nhiệm vụ và phải chọn đúng một nhánh cho mỗi yêu cầu.

Việc đóng băng bảo toàn cách một nhánh xử lý yêu cầu khi được gọi. Tuy nhiên, bộ định tuyến có thể ngừng chọn nhánh đó khi xuất hiện thêm ứng viên. Mục tiêu là duy trì tỷ lệ chọn đúng trên các nhiệm vụ cũ đồng thời nhận diện được nhiệm vụ mới. Ở mỗi bước học, bộ định tuyến chỉ có dữ liệu gắn nhãn của nhiệm vụ hiện tại và thống kê tích lũy từ các nhiệm vụ trước.

## 2. Các nghiên cứu liên quan

EPI xác định nhiệm vụ dựa trên khoảng cách Mahalanobis từ biểu diễn đầu vào đến các tâm lớp.[^1] GeoRoute chọn không gian con mô tả tốt nhất trạng thái ẩn của đầu vào.[^2] Cách chấm điểm này giữ nguyên điểm của các nhánh cũ khi thêm nhánh mới. Tuy nhiên, bảo toàn thứ hạng giữa các nhánh cũ chưa bảo đảm nhánh đứng đầu vẫn thắng khi có thêm ứng viên.

GainLoRA trực tiếp hạn chế ảnh hưởng của nhánh mới lên nhiệm vụ cũ bằng cách điều tiết đóng góp của nhiều nhánh.[^3] Khi hệ thống chỉ chọn một nhánh, ngay cả một chênh lệch điểm rất nhỏ cũng có thể chuyển toàn bộ yêu cầu sang nhánh khác.

Trong hội thoại, CASA-NLU cho thấy lịch sử giúp nhận diện ý định hiện tại.[^4] Điều còn cần giải thích là khi nào chính lịch sử ấy lại khiến bộ định tuyến ưu tiên một nhiệm vụ khác, đặc biệt nếu hệ thống chỉ học nhiệm vụ đó về sau.

## 3. Khoảng trống nghiên cứu

Sau khi hỏi đặt xe đến Đà Nẵng, người dùng nói “Tìm khách sạn ở đó”. Lịch sử cho biết địa điểm cần tìm, nhưng việc đặt xe đã thuộc về lượt trước. Nếu hệ thống học tìm khách sạn trước rồi mới học đặt xe, chính thông tin từng giúp hiểu yêu cầu có thể khiến bộ định tuyến chuyển nó sang nhánh đặt xe.

Khoảng trống ở đây là chưa tách được phần lỗi gắn với lịch sử khỏi mức cạnh tranh vốn tăng khi có thêm lựa chọn. Khi giữ nguyên điểm của các nhánh cũ, liệu việc thêm nhánh tương ứng với ý định trước đó có gây nhiều lỗi hơn việc thêm một nhánh đối chứng? Nếu có, làm thế nào để bộ định tuyến vẫn tận dụng được lịch sử khi không thể xem lại các mẫu cũ?

## 4. Bằng chứng về vai trò của ngữ cảnh

Chúng tôi dùng 24 ý định trong Schema-Guided Dialogue (SGD) làm mã nhiệm vụ.[^5] Mỗi ý định có 46 mẫu học và 48 mẫu kiểm tra. Tập kiểm tra gồm 1.152 lượt thuộc 1.014 hội thoại. Thí nghiệm đo khả năng chọn đúng ý định, chưa đo chất lượng câu trả lời của các nhánh LoRA.

Để kiểm soát mức độ dễ nhầm vốn có giữa các ý định, chúng tôi xét cùng một ý định đích T trong hai nhóm hội thoại mà lượt trước gần nhất có đúng một ý định được gắn nhãn A hoặc B. Từ cùng một tập sáu ứng viên có T nhưng thiếu A và B, chúng tôi lần lượt thêm riêng A hoặc B mà không đổi điểm cũ. Ở nhóm A xuất hiện trước T, A là đối thủ gắn với lịch sử và B là đối chứng. Ở nhóm còn lại, hai vai trò đảo ngược. Chúng tôi lấy trung bình đều hai chiều, rồi lần lượt lấy trung bình theo cặp và theo ý định đích.

Trên [111 cặp đối thủ thuộc 22 ý định đích](../access_v1/matched.csv), khi bộ định tuyến Mahalanobis lấy trung bình biểu diễn ẩn trên toàn đầu vào, đối thủ gắn với lịch sử làm giảm độ chính xác nhiều hơn đối chứng 8,96 điểm phần trăm trên T5-Large và 15,92 điểm trên MiniLM. Khi vẫn mã hóa chung nhưng chỉ lấy trung bình tại các vị trí của câu hiện tại, chênh lệch lần lượt còn −0,63 và 0,47 điểm. Ta kiểm soát được việc thêm ứng viên, nhưng lịch sử hội thoại vẫn là dữ liệu quan sát.

Kết quả này gợi ý ưu tiên các vị trí của câu hiện tại. Tuy nhiên, [một thí nghiệm với bộ phân loại ridge](../access_v3/summary.csv) cho thấy giới hạn của lựa chọn này. Chúng tôi giữ lại lượt trao đổi gần nhất và so sánh hai cách lấy trung bình trên cùng đầu ra của bộ mã hóa. Trên T5-Large, chuyển từ câu hiện tại sang toàn đoạn làm độ chính xác giảm từ 87,65% xuống 82,54% ở 599 lượt chưa có ý định đích trong lịch sử. Ngược lại, ở 553 lượt mà ý định đích đã xuất hiện cùng ý định khác trong lượt người dùng trước, độ chính xác tăng từ 65,82% lên 92,80%. Với MiniLM, độ chính xác cũng giảm 5,01 điểm ở nhóm đầu và tăng 7,23 điểm ở nhóm sau. Thành phần ý định khác nhau giữa hai nhóm nên chưa thể quy toàn bộ chênh lệch cho sự lặp lại của ý định.

## 5. Ý tưởng cốt lõi

Hai cách tổng hợp biểu diễn có ưu thế khác nhau tùy yêu cầu. Một khả năng là học cách phối hợp chúng riêng cho từng đối thủ mới. Tuy nhiên, khi trộn đều điểm của hai cách đọc và thêm từng nhánh ở các bước 9–24, [số mẫu cũ chuyển từ đúng sang sai có trung vị bằng hai](../access_v3/risk_summary.csv) trên cả hai mô hình. Ngay cả khi cho phép xem lại dữ liệu cũ, mỗi bước cũng cung cấp ít ví dụ trực tiếp về lỗi do đối thủ mới gây ra.

Chúng tôi đề xuất học một quy tắc chung từ những yêu cầu mà hai cách đọc bất đồng. Nếu chỉ một cách đọc chọn đúng, nhãn nhiệm vụ cho biết nên ưu tiên cách đó. Một lời xác nhận như “Đúng rồi” có thể cần đến lượt trước dù người dùng đang đặt xe hay đặt phòng. Giả thuyết của chúng tôi là các dấu hiệu như vậy lặp lại giữa nhiều nhiệm vụ. Khi đó, bộ định tuyến có thể học từ mọi lần bất đồng có đáp án rõ ràng mà không cần chờ từng đối thủ cụ thể gây lỗi trên mẫu cũ.

## 6. Đóng góp và phạm vi kết luận

Về thực nghiệm, chúng tôi tách tác động của việc thêm ứng viên khỏi sự thay đổi của bộ định tuyến bằng cách giữ cố định điểm số. Việc đảo vai trò hai đối thủ còn cho phép đo phần tổn thất gắn với lịch sử sau khi đã cân bằng danh tính đối thủ.

Về phương pháp, chúng tôi dùng bất đồng giữa hai cách đọc để tạo nhãn học trọng số ngữ cảnh ngay khi mỗi nhiệm vụ xuất hiện. Cơ chế này không cần chú thích ngữ cảnh hay lưu từng mẫu cũ. Đổi lại, với cùng một câu và cùng tham số, bộ điều chỉnh không biết đối thủ nào vừa xuất hiện. Do đó, cần kiểm tra riêng liệu lợi ích về độ chính xác có đi kèm với giảm tổn thất do cạnh tranh hay không.

## 7. Chi tiết phương pháp

Bộ mã hóa đóng băng nhận câu hiện tại, tiếp theo là câu người dùng trước và phản hồi của hệ thống. Sau một lần mã hóa, chúng tôi lấy trung bình các trạng thái ẩn riêng cho câu hiện tại, lượt trao đổi trước và toàn đoạn, rồi chuẩn hóa từng vector về độ dài đơn vị. Hai bộ phân loại ridge dùng vector thứ nhất và thứ ba để chấm điểm từng nhánh. Cả hai đều có thông tin lịch sử qua cơ chế chú ý. Chúng khác nhau ở các vị trí được đưa trực tiếp vào phép lấy trung bình.

Khi học nhiệm vụ mới, chúng tôi cập nhật hai ma trận tích lũy cho từng bộ phân loại, một ghi tích chéo giữa các đặc trưng và một ghi tích chéo giữa đặc trưng với nhãn. Từ nghiệm ridge, chúng tôi tính dự đoán cho từng mẫu mới như thể đã loại chính mẫu đó khỏi tập học (leave-one-out). Thao tác này tránh dùng khả năng ghi nhớ mẫu để đánh giá hai cách đọc. Nhãn điều chỉnh bằng 1 nếu chỉ cách đọc toàn đoạn đúng và bằng 0 nếu chỉ cách đọc câu hiện tại đúng. Các mẫu còn lại chỉ dùng để học hai bộ phân loại.

[Bộ hồi quy ridge](../access_v2/online.py) với hệ số phạt 1 dự đoán nhãn điều chỉnh từ vector câu hiện tại ghép với vector lượt trước, sau khi chuẩn hóa vector ghép. Khi suy luận, chúng tôi giới hạn đầu ra w trong đoạn [0, 1], nhân điểm toàn đoạn với w và điểm câu hiện tại với 1 − w, rồi chọn nhánh có tổng điểm cao nhất. Khi chưa có nhãn điều chỉnh, hai bộ điểm có trọng số bằng nhau. Sau mỗi nhiệm vụ, hệ thống giữ các thống kê tích lũy để cập nhật mô hình và loại bỏ các mẫu đã học.

Với hệ số phạt ridge 0,1 trên T5-Large và 1 trên MiniLM cho hai bộ phân loại, chúng tôi lấy trung bình qua [năm lần lấy mẫu và năm thứ tự học](../access_v3/paired.csv). So với trộn đều, học trọng số đưa độ chính xác cuối chuỗi từ 90,36% lên 91,12% trên T5-Large và từ 89,98% lên 90,12% trên MiniLM. Cho phép tính lại nhãn điều chỉnh trên toàn bộ mẫu cũ ở mỗi bước chỉ tăng thêm lần lượt 0,32 và 0,23 điểm phần trăm.

Trên các yêu cầu thuộc tám nhiệm vụ đầu, chúng tôi giữ nguyên điểm cuối chuỗi rồi mở rộng tập ứng viên từ 8 lên 24. Khi chuyển từ trộn đều sang học trọng số, mức giảm độ chính xác tăng từ 5,00 lên 5,35 điểm trên T5-Large và giảm từ 7,19 xuống 7,10 điểm trên MiniLM. Như vậy, bộ điều chỉnh cải thiện độ chính xác cuối chuỗi trong hai cấu hình này, nhưng chưa cho thấy khả năng bảo vệ nhất quán các quyết định đúng trước đối thủ mới.

[^1]: Zhicheng Wang et al., “[Rehearsal-free Continual Language Learning via Efficient Parameter Isolation](https://aclanthology.org/2023.acl-long.612/),” ACL 2023, §3.
[^2]: Yazan Alshoibi and Naeemullah Khan, “[Task Identity Lives in a Subspace](https://arxiv.org/abs/2612.34486),” arXiv:2612.34486, 2026, abstract.
[^3]: Yan-Shuo Liang, Jia-Rui Chen, and Wu-Jun Li, “[Gated Integration of Low-Rank Adaptation for Continual Learning of Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2025/hash/63692d8d567db671c700df5df912204a-Abstract-Conference.html),” NeurIPS 2025, §3.
[^4]: Arshit Gupta et al., “[CASA-NLU: Context-Aware Self-Attentive Natural Language Understanding for Task-Oriented Chatbots](https://aclanthology.org/D19-1127/),” EMNLP-IJCNLP 2019, 1285–1290.
[^5]: Abhinav Rastogi et al., “[Towards Scalable Multi-domain Conversational Agents: The Schema-Guided Dialogue Dataset](https://arxiv.org/abs/1909.05855),” AAAI 2020. Các phép đo định tuyến trong bài do nhóm nghiên cứu thực hiện.

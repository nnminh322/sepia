# Từ nhận diện task tới đọc yêu cầu trong ngôn ngữ

[Ba câu hỏi và đánh giá hướng nghiên cứu](README.md) · [Các phép thử](results.md) · [Bảng prior work về cô lập tham số](../isolation_prior_work/evidence.md)

Rà soát chọn lọc tới 25/12/2026. Phân biệt công trình thực sự nghiên cứu CL hoặc định tuyến LoRA với các công trình được mượn để đặt giả thuyết về ngôn ngữ. Các số tự đo nằm riêng ở [results.md](results.md). Không có đối chiếu trực tiếp cùng giao thức với toàn bộ công trình dưới đây.

## 1. Phạm vi của nhận xét về prior work

| Cơ chế | Điều đã có | Có thể và chưa thể suy ra |
|---|---|---|
| [EPI, ACL 2023 §3](https://aclanthology.org/2023.acl-long.612/) | Phân bố của biểu diễn đã ngữ cảnh hóa, tâm từng lớp và covariance chung. | Có thể chứa thông tin về nghĩa. Giả thuyết cần kiểm tra là các yếu tố khác quyết định khoảng cách tới tâm. Mahalanobis một tâm trong pilot chưa tái lập EPI. |
| [SwitchCIT §4](https://arxiv.org/pdf/2407.11780v2) | Token cuối của instruction qua một mô hình nhỏ, MLP để phân loại. | Đọc riêng instruction đã có. Chưa biết tính tổng quát khi hoán đổi vai trò hai tiêu chí trong cùng tập từ. |
| [Latent-LoRA, Findings EMNLP 2026 §3](https://aclanthology.org/2026.findings-emnlp.1390/) | Trung bình embedding token trước contextualization, sau đó GMM. | Có giới hạn chính xác cho đầu vào cùng multiset token nếu bỏ vị trí và không có kênh phụ. Chặn này áp vào **router**. Dự đoán cuối vẫn có thể dùng thứ tự token. |
| [GeoRoute, bản thảo 21/12/2026 §3–4](https://arxiv.org/html/2612.34486v1) | Mean pooling trạng thái ngữ cảnh, chọn theo residual ngoài không gian con của task. Đã loại dòng có tên task/dataset và đo oracle gap. | Không gian con mô tả nơi dữ liệu biến thiên mạnh. Hướng có phương sai lớn không nhất thiết là hướng phân biệt yêu cầu. Kiểm tra hạng 32 tại cùng biểu diễn chỉ là đối chứng cơ chế. |
| [PFD, ICML 2025](https://proceedings.mlr.press/v267/cheng25j.html), [SAPT, ACL 2024](https://aclanthology.org/2024.acl-long.625/) và [TILA-CT, bản thảo](https://arxiv.org/abs/2611.11684) | Dùng đặc trưng theo tầng, attention học được hoặc key bộ nhớ. | Không thể quy một định lý về mean pooling token thô cho các cơ chế này. Cần thí nghiệm đúng checkpoint hoặc tái lập mới được phát biểu về họ. |
| [LoRAUTER §3.3](https://arxiv.org/pdf/2601.21795), [LoRAWeaver §3](https://arxiv.org/pdf/2611.17340) | Truy xuất bằng task embedding từ encoder đã học đối sánh hoặc đo hướng phản ứng trong không gian đầu ra của LoRA. | Hai nguồn khác nhau của thông tin. Phản ứng adapter có thể liên quan năng lực, song vẫn cần kiểm tra yêu cầu nào đang được áp dụng. Đây là nghiên cứu routing kho adapter, không đồng nhất với replay-free CL. |

Điểm có thể công bố sau khi có kiểm chứng là **độ nhạy sai chỗ dưới những can thiệp cụ thể**. Không được gán thất bại cho thiếu hiểu biết chung của LLM. Router có thể chọn sai vì không đọc được, không được học cách đọc, hoặc vì mục tiêu huấn luyện chỉ yêu cầu nhận ra nguồn.

## 2. Ngôn ngữ cho ta biết cần kiểm tra cái gì

- [PAWS, NAACL 2019](https://aclanthology.org/N19-1131/) và [HANS, ACL 2019](https://aclanthology.org/P19-1334/) cho tiền lệ về cách phá tương quan từ vựng và quy tắc cú pháp trong nhận diện paraphrase và NLI. Câu hỏi ở đây là **phép tính nào cần thực hiện** trước khi giải NLI. Các nhãn về phép tính do thiết kế câu hỏi xác định, khác nhãn entailment của cặp văn bản.
- [FollowIR](https://arxiv.org/abs/2403.15246) thay chỉ dẫn để xem độ liên quan của tài liệu đổi thế nào. [One prompt is not enough, Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.919/) chỉ ra độ nhạy của phép đánh giá embedding với cách chọn prompt. Chỉ thay paraphrase chưa kiểm tra được việc router có phản ứng khi thực sự đổi yêu cầu.
- [Instruction Embedding](https://arxiv.org/abs/2409.19680) xây benchmark và phương pháp PIE để biểu diễn task thay vì chủ đề. Tác giả đã xét fine-tuning đối sánh và cách lấy biểu diễn token cuối. “Embedding tập trung vào task” là mục tiêu đã có. 
- [Probing structural constraints of negation](https://aclanthology.org/2023.nodalida-1.54/) và [Polarity inversion operators in PLM](https://aclanthology.org/2025.conll-1.20/) đặt vấn đề về cấu trúc và phép đảo cực. [Probing for Negation, AACL 2026](https://aclanthology.org/2026.aacl-long.294/) khai thác attention và can thiệp biểu diễn để tìm đích của phủ định trong retrieval ảnh. Việc nhắm vào phạm vi tác động và dùng attention riêng lẻ không đủ để nhận ưu tiên mới.

## 3. Nội bộ mô hình cho ta các giả thuyết nào?

### Trạng thái token và liên kết vai trò

[How do Language Models Bind Entities in Context?, ICLR 2024](https://arxiv.org/abs/2310.17191) nghiên cứu gắn thực thể với thuộc tính bằng can thiệp. [How Language Models Combine Multiple Binding Mechanisms, 20/12/2026](https://arxiv.org/abs/2612.33725) phân tích các không gian con cho nhiều kiểu truy xuất thông tin liên kết. [Do Large Language Models know who did what to whom?](https://arxiv.org/abs/2504.16884) tìm thấy thông tin vai tác thể và đối thể ở một số attention head dù độ giống biểu diễn câu tổng thể phản ánh cú pháp mạnh hơn. Đây là lý do thử token hoặc attention có chọn lọc. Các bài này không chứng minh T5 có sẵn một tọa độ chung cho “được hỏi” và “bị bỏ qua”.

### Một vector hay nhiều cơ chế

[Davidson và cộng sự, NeurIPS 2025](https://arxiv.org/abs/2505.12075) thấy phần chồng lấn chưa hoàn toàn giữa function vector rút từ ví dụ và từ chỉ dẫn. [Shared Lexical Task Representations, ICML 2026](https://proceedings.mlr.press/v306/yang26al.html) lại tìm thấy một số head liên quan tới task được dùng chung giữa các kiểu prompt. Hai kết quả có thể cùng đúng do xét thành phần và phép kiểm tra khác nhau. [How LLMs Follow Instructions, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.453/) có kết quả về chia sẻ một phần theo kỹ năng và thời điểm tín hiệu xuất hiện. Một số thông tin chỉ xuất hiện muộn trong quá trình sinh, nên cần kiểm tra khả năng đọc **trước khi chọn nhánh**.

### Geometry và diễn giải nhân quả

[Patches of Nonlinearity](https://arxiv.org/abs/2602.07930) báo cáo khả năng tách tuyến tính của instruction vector bên cạnh tương tác nhân quả phi tuyến. [Abstract representational geometry supports inference](https://arxiv.org/abs/2606.23345) dùng khả năng khái quát xuyên điều kiện và mức song song của hướng mã hóa trong một nhiệm vụ suy luận khác. Đây là phép kiểm tra phù hợp hơn nhìn cụm t-SNE khi quan tâm một biến có được mã hóa nhất quán qua các bối cảnh. [Embedding Geometry Shapes LLM Routing](https://arxiv.org/abs/2610.19198) chỉ ra hạn chế của hàng xóm trong không gian semantic và kiểm nghiệm đặc trưng token cuối tầng sâu khi chọn LLM. Đó là chọn mô hình để trả lời, không phải dự đoán ID của một nhánh CL.

[How Reliable are Causal Probing Interventions?](https://arxiv.org/abs/2408.15510) là lưu ý về suy luận từ probe. Có thể chứng minh vector còn thông tin bằng một bộ đọc có kiểm định. Để nói bộ định tuyến hiện dùng thông tin đó, phải can thiệp lên đúng đường mà nó đọc và kiểm tra thay đổi quyết định, có đối chứng về độ lớn, vị trí và hiện tượng lệch khỏi phân phối. Không suy động cơ của mạng từ trọng số attention hoặc cosine riêng lẻ.

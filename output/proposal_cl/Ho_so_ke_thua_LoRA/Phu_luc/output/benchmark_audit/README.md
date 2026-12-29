# SigRoute có còn dư địa trên các benchmark continual learning của LLM?

Rà soát tài liệu ngày 25/12/2026. Đây là tổng hợp có chọn lọc về học tuần tự các nhiệm vụ văn bản với ranh giới biết lúc học, ưu tiên backbone decoder-only, không có ID tường minh khi suy luận và không lưu mẫu cũ. Các kết quả T5 được ghi riêng để đối chiếu với bản nộp. Không chạy mô hình, tính lại điểm hoặc thiết kế benchmark mới.

## 1. Quyết định nghiên cứu

Giữ Long Sequence, SuperNI theo giao thức CL 15 nhiệm vụ và TRACE gốc. Ba bộ này đã có các nhóm nghiên cứu khác nhau sử dụng cho continual learning. Đưa TRACE lên trước khi bàn về LLM sinh văn bản. Dùng Long Sequence để so với các nghiên cứu cô lập tham số và kiểm tra chuyển giao giữa những nhiệm vụ có quan hệ. Giữ SuperNI để kiểm tra khả năng duy trì nhiều dạng đầu ra. Chưa có bằng chứng rằng tăng độ chính xác nhận diện task là một đóng góp chính có giá trị trên cả ba bộ.

Câu hỏi nên giữ là liệu **quyền dùng các cập nhật từ quá khứ có cải thiện khả năng học nhiệm vụ mới so với huấn luyện riêng trên cùng backbone và cùng ngân sách, đồng thời giữ được chất lượng các nhiệm vụ cũ khi không được cấp ID**. Câu hỏi này đã có tiền lệ. Điểm mới của một bài phương pháp phải đến từ cơ chế tạo ra lợi ích và bằng chứng giải thích cơ chế ấy.

## 2. Benchmark và giao thức

Không có cơ quan duy nhất chứng nhận benchmark CL. Tiêu chí ở đây là chuỗi nhiệm vụ và cách chấm đã công bố, có sử dụng độc lập trong cộng đồng, và phép đo phù hợp với câu hỏi của bài. Cùng dữ liệu nhưng đổi đơn vị nhiệm vụ, mục tiêu dự đoán hoặc quyền biết ID sẽ thay đổi ý nghĩa của kết quả.

| Bộ dữ liệu hay giao thức | Căn cứ và vai trò |
|---|---|
| Standard CL, 5 datasets | Amazon, Yelp, AG News, Yahoo, DBpedia. [Progressive Prompts](https://arxiv.org/pdf/2301.12314), [O-LoRA, bảng 7](https://arxiv.org/pdf/2310.14152) và [SLoRA, bảng 3](https://aclanthology.org/2026.acl-long.247.pdf) dùng các chuỗi phân loại. Đối chứng lịch sử tốt, phạm vi đầu ra hẹp. Kiểm tra kỹ biến thể có gộp nhãn và số task. |
| Long Sequence, 15 task | Mở rộng bằng GLUE, SuperGLUE và IMDb. [O-LoRA, bảng 7](https://arxiv.org/pdf/2310.14152#page=13) và [SAPT](https://aclanthology.org/2024.acl-long.625.pdf) dùng các quy ước đánh số khác nhau. Đối chiếu [thứ tự trong repo](../../scripts/run_sepia_trace_llama_cl.sh#L629) cho thấy O3 của SigRoute trùng thứ tự 6 của O-LoRA, O4 trùng thứ tự 4. Trùng thứ tự chưa xác nhận cùng split, prompt, ngân sách hay giải mã. |
| SuperNI | [Nguồn gốc](https://arxiv.org/abs/2204.07705) là 1.616 nhiệm vụ để nghiên cứu làm theo chỉ dẫn và khái quát. Biến thể CL có 15 task từ năm nhóm, hai thứ tự. [SAPT](https://aclanthology.org/2024.acl-long.625/), [PFD](https://proceedings.mlr.press/v267/cheng25j.html) và [Latent-LoRA, §4](https://aclanthology.org/2026.findings-emnlp.1390.pdf) là bằng chứng sử dụng. Có nhiệm vụ tạo hội thoại trong chuỗi văn bản cố định. Không yêu cầu hệ tương tác với môi trường. |
| TRACE | [Benchmark gốc](https://arxiv.org/pdf/2310.06762) được xây dựng cho CL trên LLM. Gồm C-STANCE, FOMC, MeetingBank, Py150, ScienceQA, NumGLUE-cm, NumGLUE-ds, 20Minuten. [Mã đánh giá SigRoute](../../src/sigroute/evaluation/metrics_trace.py#L43) dùng accuracy, ROUGE-L, độ tương tự mã và SARI tùy task. [Any-SSR](https://openaccess.thecvf.com/content/ICCV2025/papers/Tong_Any-SSR_How_Recursive_Least_Squares_Works_in_Continual_Learning_of_ICCV_2025_paper.pdf) và [SLoRA](https://aclanthology.org/2026.acl-long.247.pdf) sử dụng bộ này. OP là trung bình nhiều loại điểm. |
| MMLU | [Bộ câu hỏi 57 lĩnh vực](https://arxiv.org/abs/2009.03300) đo khả năng trả lời trắc nghiệm. Đánh giá trước và sau CL có thể phản ánh biến động năng lực tổng quát. [O-LoRA](https://arxiv.org/pdf/2310.14152) và [VR-WhitenLoRA](https://arxiv.org/pdf/2612.12461) dùng MMLU trong vai trò này. Dự đoán môn học của câu hỏi là phép đo khác. |
| Schema-Guided Dialogue (SGD) | [Dữ liệu hội thoại hướng nhiệm vụ](https://arxiv.org/abs/1909.05855) có tiền lệ trong [CL cho hội thoại, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.590.pdf). [CITB](https://aclanthology.org/2023.findings-emnlp.633.pdf) cũng có các chuỗi instruction tuning thiên về hội thoại. Đều nằm ngoài trọng tâm hiện tại. |
| CoLES | [Bản thảo mới ngày 24/12/2026](https://arxiv.org/pdf/2612.40958), sáu nhiệm vụ hậu huấn luyện. Đúng câu hỏi ổn định và tiếp thu. Chưa đủ bằng chứng sử dụng độc lập để coi là benchmark chủ lực. |

Cần kiểm tra danh sách nhiệm vụ trước khi so kết quả. [Meta-UCF, ICLR 2026, phụ lục C](https://proceedings.iclr.cc/paper_files/paper/2026/file/12202970782399ee67981dc5269c3b8a-Paper-Conference.pdf#page=18) ghi TRACE-8 nhưng liệt kê HotpotQA, XNLI-en, CodeSearch-Java, GSM8K-synth, StackOverflow, SciQ, WikiSQL và TyDiQA-GoldP. [TILA-CT](https://arxiv.org/pdf/2611.11684) sử dụng CT-Pipeline với JEC-QA và MedMCQA. Chưa thể đưa hai hàng này vào bảng TRACE gốc.

## 3. Bằng chứng định lượng

Mỗi hàng dưới đây là số tác giả công bố trong thiết lập của họ. Không xếp hạng chéo giữa các hàng. AP, AA và OP mô tả điểm cuối chuỗi. FM hoặc F.Ra đo mức giảm so với đỉnh theo định nghĩa của từng bài. BWT so thời điểm cuối với ngay sau khi học, giá trị âm là giảm. BWT trung bình bằng 0 có thể che bù trừ giữa các task. FWT trong bảng là so sau khi học task đích với học riêng. Trong [CITB, §3](https://aclanthology.org/2023.findings-emnlp.633.pdf) FWT đo zero-shot trước khi học đích.

| Nguồn | Thiết lập | Kết quả cần chú ý |
|---|---|---|
| [EPI, ACL 2023, bảng 2](https://aclanthology.org/2023.acl-long.612.pdf) | 5-datasets, full | 77,3 so với 79,0 khi được cấp ID. Đây là kết quả phân loại gốc. Không thể lấy làm trần cho LLaMA trên TRACE. |
| [SAPT, ACL 2024, bảng 1](https://aclanthology.org/2024.acl-long.625.pdf#page=6) | T5-Large, Long Sequence | EPI do nhóm SAPT triển khai lại đạt AP 75,15, F.Ra 1,61, FWT −0,77. SAPT-LoRA đạt 82,02, 1,50 và +1,86, dùng dữ liệu sinh để replay. |
| [PFD, ICML 2025, bảng 3](https://proceedings.mlr.press/v267/cheng25j.html) | LLaMA-2-13B, PFD-L2 | Long Sequence có AP 84,75, F.Ra 0,39, FWT −0,98. SuperNI có AP 56,47, F.Ra 0,27, FWT +0,05. Cùng bảng, SAPT-LoRA có FWT +0,78 và +0,81. Chênh lệch điều kiện học giữa các phương pháp vẫn tồn tại. |
| [Any-SSR, ICCV 2025, bảng 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Tong_Any-SSR_How_Recursive_Least_Squares_Works_in_Continual_Learning_of_ICCV_2025_paper.pdf#page=7) | LLaMA-2-7B-Chat, TRACE | OP 55,69 và BWT xấp xỉ 0 ở cả hai thứ tự. Cần đối chiếu cách lấy mẫu validation để huấn luyện router khi xét điều kiện online. |
| [SLoRA, ACL 2026, bảng 1, 3, 6](https://aclanthology.org/2026.acl-long.247.pdf) | Llama-3.1-8B-Instruct, TRACE | Seq-LoRA 52,81, SLoRA-Pre 60,19, học từng task riêng 66,96. Khoảng 6,77 điểm gồm cả ảnh hưởng lúc học và về sau. Bảng 6 so ngay sau học trên bốn task và Llama-3-8B với Seq-LoRA, không đo hiệu quả so với học riêng trên cả tám task. Standard CL với Llama-3-8B đạt 76,19 cho SLoRA-Pre, 75,68 cho O-LoRA và 62,48 cho Seq-LoRA. |
| [Latent-LoRA, Findings EMNLP 2026, bảng 1 và 3](https://aclanthology.org/2026.findings-emnlp.1390.pdf) | Llama-3-8B, SuperNI | AP 56,09 và 56,33, FM 0,01 ở cả hai thứ tự. GainLoRA trong bảng này có FM 1,91 và 2,10. Trên T5-Large, Latent-LoRA có FM 0,57 và 0,73 ở Long Sequence. |
| [LiT, bản thảo 11/2026, bảng 1](https://arxiv.org/pdf/2611.41224#page=5) | Qwen3-8B, TRACE | LoRA có OP 57,49 và BWT −10,83. LiT đạt 65,97 và −1,25. Đây là so sánh trong bài cho mô hình cập nhật tuần tự. Không suy ra sai số của router cô lập. |
| [VR-WhitenLoRA, bản thảo 12/2026, bảng 1](https://arxiv.org/pdf/2612.12461#page=6) | Llama-3.1-8B-Instruct, TRACE | OP 66,08, Fgt 0,67. Đo thêm MMLU và GSM8K sau chuỗi. Không trừ điểm này khỏi single-task của bài khác. |
| [GeoRoute, bản thảo 12/2026, §4.5 và bảng 10](https://arxiv.org/html/2612.34486v1) | Long Sequence | T5-Large, rank 16, 10 epoch, tách riêng đạt AP 82,3, quên 0,2, FWT 0. Chia sẻ đạt 82,3, quên 0,5, FWT +0,4. Với công thức O-LoRA một epoch, chia sẻ đạt FWT +3,2. Có nhiều biến thay đổi. Trên Qwen3.5-4B-Base, AP 84,4 và quên 0,4 ở một epoch, số expert vẫn là 15 kể cả khi bật chia sẻ. |

## 4. Đọc lại bằng chứng của SigRoute

[Bản nộp, bảng 1–5](../../submission/17901_SigRoute_Distributional_.pdf#page=6) dùng ba chuỗi phù hợp. Trên LLaMA-2-7B, Long O3/O4 có AP 85,92/86,17 và mức quên 0,09/0,03. Trên LLaMA-3-8B, SuperNI O1/O2 có AP 57,62/57,96 và mức quên 0,06/0,10. Trên LLaMA-2-7B-Chat, TRACE có OP 59,77/59,52 và BWT −0,25/−0,30. Đây là số báo cáo của bản nộp, chưa được tái lập trong lần rà soát này. FT trong bảng SigRoute là forgetting, khác FWT.

Trong bảng 5, với T5-Large và bộ expert cuối giữ cố định, ép đúng ID đưa AP SuperNI O1 từ 52,50 lên 52,50 và Long O4 từ 81,47 lên 81,56. Đây là lợi ích ròng của việc trả mọi câu về đúng ID ở cuối chuỗi. Nó không đo quên theo thời gian, không phải trần của mọi phương pháp kết hợp nhánh. Trong [phản hồi reviewer](../../submission/sigroute_openreview_reviews.md#L148), so sánh cùng bộ expert giữa EPI-style và SigRoute là 81,30 và 81,47. Khoảng cách 0,17 nhỏ hơn nhiều so với 3,81 khi dùng đối chứng một thành phần ở bảng 5. EPI-style là bản điều chỉnh, không phải tái lập nguyên bài EPI.

[Phản hồi về huấn luyện](../../submission/sigroute_openreview_reviews.md#L159) cho thấy ngay cả khi cấp ID, thay đổi huấn luyện cải thiện 1,18 điểm trên Long O4. So sánh này gộp nhiều thay đổi. Vì vậy, chưa thể quy 1,18 điểm cho transfer, cũng chưa thể quy toàn bộ cho regularization.

| Phân tích cũ | Kết luận được phép giữ |
|---|---|
| [Sáu lỗi Mahalanobis](../gap_audit/README.md) | Sáu trên 55.650 là dự đoán ngoài fold trên train. Không phải lỗi test của EPI, cũng không phải số câu trả lời cũ bị quên. |
| [SuperNI và các bộ intent](../id_ext/README.md) | Dự đoán nguồn từ 240 mẫu SuperNI và phân loại ý định cho biết khả năng nhận diện nguồn trên tập con. Không chấm chất lượng đáp án từng bước. |
| [TRACE, MMLU, QuAIL, SGD](../access_v1/protocol.md) | TRACE dùng 512 truy vấn để đo ID. MMLU đo môn học, SGD dùng 24 ý định, QuAIL dùng loại câu hỏi. Các phép đo này không chạy quá trình học và chấm câu trả lời theo chuỗi gốc. Loại khỏi bằng chứng chính. |
| [O4 với 128 mẫu và head tuyến tính](../acquisition/README.md) | Có thể tạo giả thuyết về tái sử dụng biểu diễn. Biết ID, thay mục tiêu đầu ra và dùng lựa chọn nguồn có thông tin từ ngân sách lớn khiến kết quả chưa thể đại diện cho hệ CL gốc. |

## 5. Hai trục cần giữ khi đánh giá paper

**Quên.** Một nhiệm vụ được chấm ngay sau khi học và sau các bước sau đó, trên cùng tập đánh giá. Nếu toàn bộ đường tính cũ bất biến thì khi cấp đúng ID, kết quả của nó cũng bất biến với giải mã xác định. Khi giấu ID, đo hiệu năng thực và phần thay đổi theo thời gian. Chỉ sai ID tại thời điểm cuối không đủ để xác nhận quên. Cần xét cả điểm tuyệt đối vì hệ học yếu cũng có thể quên ít.

**Học mới và kế thừa.** Điểm trên task vừa học thể hiện mức tiếp thu. Muốn gán công cho lịch sử, so với học riêng từ cùng backbone, cùng số nhãn, cùng cách đọc và ngân sách cập nhật. Giữ đối chứng huấn luyện giống hệt nhưng tắt truy cập nguồn cũ khi cần giải thích cơ chế. Hệ có thể đạt điểm cuối cao nhờ bảo toàn từng expert dù lịch sử chưa giúp học tốt hơn. Ngược lại, FWT dương có thể bị mất khi các task sau làm thay đổi đường suy luận.

**Dư địa.** Với kho expert đóng băng tăng theo task, giảm thêm mức quên trung bình qua nhận diện ID là giả thuyết yếu. Khi hệ chia sẻ biểu diễn để học tốt hơn, vấn đề đáng kiểm tra là có giữ được mức quên thấp như khi tách riêng hay không. Tín hiệu có giá trị nhất là FWT dương ổn định trên các backbone decoder-only, dưới cùng ngân sách và quyền dùng dữ liệu, đồng thời giữ điểm cuối và mức quên tương đương hoặc tốt hơn nhánh học riêng. Nếu chỉ có lợi ở cặp review gần nhau, giới hạn kết luận trong phạm vi ấy. Các bảng hiện tại chưa xác lập cơ chế nào đạt được mục tiêu này một cách tổng quát.

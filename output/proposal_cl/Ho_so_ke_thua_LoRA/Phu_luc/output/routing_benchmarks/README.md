# Chọn benchmark và kiểm tra lại phương pháp routing

[Đọc lại bảng 2×2](checks.txt) · [O4 theo từng cặp](pairs.csv) · [BANKING77 theo bước](bank_steps.csv) · [Độ giảm trên task cũ](retention.csv) · [Dự đoán BANKING77](bank_predictions.csv)

**Quyết định**. Dùng BANKING77 để sàng lọc nhanh. Nếu câu hỏi là đọc đúng thông tin trong input để chọn một nhánh đã học, ưu tiên thêm FewRel theo EoE và CLINC150 theo SEQ*. Nếu giữ phát biểu hẹp về việc hiểu instruction, các bộ class-incremental chỉ kiểm tra một phần giả thuyết. Khi đó phải báo riêng kết quả trên instruction tuning. Chưa có căn cứ chọn benchmark chỉ vì attention thắng.

## 1. Benchmark đã có giao thức CL

| Ưu tiên | Giao thức | Mục đích và giới hạn |
|---|---|---|
| 1 | [SEQ*, ACL 2024, bảng 5 và phụ lục B](https://aclanthology.org/2024.acl-long.794.pdf) trên [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) và [CLINC150](https://github.com/clinc/oos-eval). Cũng có tiền lệ [lifelong intent detection, NAACL 2022](https://aclanthology.org/2022.findings-naacl.84/) và [Revisiting CL](https://arxiv.org/abs/2611.30151). | 7 nhóm × 11 intent và 15 nhóm × 10 intent. Dùng thứ tự lớp quy định. Task ID là nhóm đến theo thời gian. Mỗi intent là một lớp. Router có thể dự đoán lớp gần nhất rồi chuyển thành nhóm. Đánh giá accuracy trên toàn bộ lớp đã thấy, thêm ID accuracy, ép đúng nhóm và biến thiên trên lớp cũ. Không có câu lệnh tách riêng. |
| 2 | [EoE, Findings ACL 2024, §5, bảng 2](https://aclanthology.org/2024.findings-acl.83.pdf) và [FEA](https://arxiv.org/abs/2209.00243) trên FewRel và TACRED | Dùng đúng 10 bước và thứ tự của EoE theo Cui et al., khác cấu hình 8 bước của SEQ*. Sau bước 10, EoE đạt 87,2% và 83,1% task identification. Đã có đối chứng EPI, chuyên gia riêng, cách lấy trung bình biểu diễn thực thể và bài toán quan hệ gần nhau. Cần so với đặc trưng cặp thực thể, giữ nguyên đánh dấu hai đối tượng. Chỉ dùng TACRED nếu có quyền truy cập. |
| 3 | [ToDCL, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.590.pdf), [repo](https://github.com/andreamad8/ToDCL), [TCL, NAACL 2025](https://aclanthology.org/2025.findings-naacl.174.pdf) | 37 miền đơn, 5 hoán vị. Không cấp ID lúc test. AdapterCL báo độ chính xác chọn adapter 95,44% cho E2E, 98,03% cho INTENT và 98,19% cho DST. TCL bảng 4 có 95,22% và 95,56% INTENT khi suy ra và biết trước ID. Thử E2E/JGA và chi phí. Không giả định có khoảng cải thiện lớn. |
| Đối chứng | [CITB, EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.633.pdf), [mã và chia tập](https://github.com/hyintell/CITB), Long Sequence O4 | Giữ đúng sơ đồ khởi tạo và 19 task InstrDialog hoặc 38 task InstrDialog++. Báo chỉ số gốc. Kiểm tra khả năng tra Definition và 32 vị trí đầu trước khi đầu tư vào router. Dữ liệu O4 ghép chéo chỉ dùng chẩn đoán. |

[Continual DST với SGD 15 miền và 5 thứ tự](https://aclanthology.org/2023.emnlp-main.235.pdf) có biến thể giả định biết miền trước (§3.1). Khi giấu miền, phải chọn miền trước khi cấp schema và tách khỏi các con số chuẩn có ID. SGD 24 intent tại chỗ không phải giao thức đó.

## 2. Sàng lọc thực tế BANKING77

Dùng dữ liệu PolyAI nguyên bản với 10.003 câu train và 3.080 câu test. Thứ tự trong [categories.json](categories.json) và phép chia chỉ số lớp cho 11 theo [mã SEQ* cố định commit](https://github.com/zzz47zzz/codebase-for-incremental-learning-with-llm/blob/cc2bf9d30e6f1324e420c41039aae251e96dd4e1/utils/dataformat_preprocess.py#L1005-L1098). Bảng 5 của bài báo ghi 7.191 và 2.800. Chưa xác nhận split giống bản chạy của tác giả. Gọi đây là thí nghiệm trên split PolyAI theo quy tắc chia task SEQ*. Code công bố đọc test thành cả dev và test cho BANKING77. Thí nghiệm này không dùng dev hay chọn cấu hình theo test.

T5-Large đóng băng, không prompt. Lưu đặc trưng để tái lập. Khi fit router, tích lũy tâm từng intent và tổng tích ngoài phần dư trong lớp tới bước hiện tại. Cosine hoặc Mahalanobis với OAS chọn intent gần nhất rồi ánh xạ sang nhóm. Mỗi nhóm có một head Mahalanobis 11 lớp riêng fit một lần trên embedding toàn câu. Khi thay đổi router, giữ nguyên các head. Đây là chẩn đoán với head cô lập, chưa chạy LoRA hoặc attention mới trên bộ này.

| Router | ID nhóm cuối | Intent khi tự route | Khi ép đúng nhóm | Mất do truy cập |
|---|---:|---:|---:|---:|
| Cosine toàn câu | 82,56 | 81,75 | 98,25 | 16,49 |
| Mahalanobis toàn câu | 91,69 | 90,71 | 98,25 | 7,53 |
| Mahalanobis lấy tối đa 32 vị trí đầu | 91,62 | 90,65 | 98,25 | 7,60 |

Tất cả token đều được contextualize. 2.940/3.080 câu test có tối đa 32 token tính cả EOS. Bộ đọc 32 vị trí bao trùm toàn bộ các câu này. Dự đoán trực tiếp qua 77 tâm Mahalanobis đạt 90,45%. Phương pháp mới cần thắng cả cách dự đoán trực tiếp. ID nhóm được suy ra từ lớp. Không diễn giải 7,53 điểm như lợi ích có thể tự động thu về.

Trên 2.640 câu của sáu nhóm trước, giữ nguyên từng câu từ khi nhóm vào hệ đến bước 7. Có 2.506 câu đúng lúc vừa học và 2.391 câu ở cuối, mất 118 và sửa 3. Accuracy giảm 4,36 điểm. Đổi sang metric cuối trong khi giữ ứng viên cũ gây mất ròng 18 câu. Sau đó mở các ứng viên còn lại gây mất 97 câu. Phân rã phụ thuộc thứ tự can thiệp. Tính OAS trên toàn train cùng lúc tái tạo chính xác mọi quyết định nhóm ở cuối. Suy giảm truy cập là có thật. Hạn chế học tuần tự so với học chung ở cùng họ mô hình chưa xuất hiện.

## 3. Đối chiếu phản biện turn2

[Phản biện](../proposal_cl/claude%20review/turn2/Danh_gia_phan_bien_identifiability.md) · [Mã factorial](../proposal_cl/claude%20review/turn2/factorial.py) · [Kết quả do tác giả cung cấp](../proposal_cl/claude%20review/turn2/ket_qua_2x2.txt)

- Tính lại từ 156 dòng CSV đã làm tròn, 39 cấu hình mỗi ô. Với cosine, D trừ B là 57,72 điểm. Khoảng 54,55 đến 60,52 theo bootstrap 13 nhóm khởi tạo như tài liệu. Các nhóm có nhiều task trùng và dùng cùng target, chưa lượng hóa biến thiên qua họ task mới. 80,01% là tỷ phần tổng bình phương trên 10 seed × 4 tập trong nhánh không đối chứng. Seed thay đổi đồng thời khởi tạo và thứ tự batch. Chưa tái huấn luyện.
- So với 32 vị trí đầu cùng Mahalanobis, D không thắng lần nào trên 39 cấu hình xung đột đặt chỉ dẫn ở đầu, thắng 39/39 khi đưa xuống cuối, chỉ thắng 1/39 khi viết lại và để ở đầu trên câu xung đột. Thử cả 32 vị trí cuối, kết hợp hai đầu và pooling theo cấu trúc nếu đề bài cung cấp ranh giới. Không suy ra attention đã học ngữ nghĩa.
- Hàng đã gặp dùng classifier nhị phân trên bốn task sentiment. Log ghi ba seed, mã hiện ghi năm. Hàm lấy mẫu của hai nhánh ở điều kiện này không bảo đảm khớp từng thân. Hàng task mới fit extractor chung trên 2, 3, 5 hoặc 7 task đầu từ tập khác, sau đó dựng prototype từ train cả 15 task. Không phải zero-shot. Câu lệnh từng task đích đã xuất hiện ở support. Đánh giá trên bank cuối. Muốn kết luận do độ mới, phải giữ cùng nhãn, họ đích, support và quy tắc chấm khi thay đổi quyền học extractor trên target.
- Mahalanobis bất biến dưới đổi cơ sở khả nghịch khi biến đổi đồng thời covariance không regularization. OAS co về bội của ma trận đơn vị nên tính bất biến tổng quát không còn chính xác. B gần A là quan sát thực nghiệm.
- H0 cần chỉ rõ mức khớp cho phép, phân phối triển khai và đầu ra chấm. Hai router có thể cùng điểm trung bình và sai trên những câu khác nhau. Nên đo bất đồng từng câu và thiệt hại bằng đáp án. Thứ tự dữ liệu tự nó không làm mất thông tin nếu đủ trạng thái lưu trữ. So joint với sequential cùng mô hình, cùng ví dụ, cùng tín hiệu và được kiểm soát ngân sách để xác định tổn thất do giới hạn lưu trữ hay tối ưu. Tách với tổn thất do tăng số đối thủ. [Continual Feature Selection](https://arxiv.org/abs/2203.01012), [Where is the Truth?](https://arxiv.org/abs/2402.06434) và [CL in the Presence of Spurious Correlation](https://arxiv.org/abs/2303.11863) đã nghiên cứu tương quan giả trong CL.
- [SGD](https://arxiv.org/abs/1909.05855) dùng dàn ý mô phỏng, con người diễn đạt lại. 14 lượt trùng chỉ đóng góp khoảng 0,09 điểm trong 6,13 điểm. Điều này chỉ ra giới hạn của quan sát đầu vào. Nó không kiểm tra sự nhập nhằng của các quy tắc khớp train.

## 4. Thí nghiệm tác động của expert trên O4

[750 truy vấn](outputs.csv) · [Theo cặp](pairs.csv) · [Mã đánh giá](pilot.py)

Tái dựng phần chỉ dẫn gốc từ quy tắc lấy mẫu trong build_encode.py và encode_tokens.py. Dùng 30 thân mỗi nguồn test sau lọc trùng train cùng nguồn và shuffle theo seed 2026. Giữ nguyên chỉ dẫn, thân và hậu tố cho cả hai expert. So trực tiếp LoRA tương ứng dataset của chỉ dẫn với LoRA tương ứng dataset của thân. Cả hai là đường chỉ định sẵn. Không có quyết định theo từng câu của attention trong CSV gốc nên chưa thể gán mức tăng EM cho attention. Kiểm hash của dữ liệu, backbone và checkpoint O4 lịch sử seed 7. T5-Large MLX bfloat16, tối đa 512 token vào, greedy tối đa 12 token ra, 1.290 lượt sinh riêng biệt. Cảnh báo ROUGE không liên quan đến EM. Hai đầu ra chưa EOS trong nhóm cùng quy ước. Dev/test của bản dữ liệu cục bộ trùng, checkpoint lịch sử có rủi ro chọn dev. Không dùng làm test xác nhận.

- 210 truy vấn gốc, 180 ghép khác nguồn cùng quy ước và 360 đổi quy ước. 360 gồm 240 đổi sentiment hai/năm mức và 120 đổi NLI hai/ba mức. Cùng thao tác lớn, khác tập nhãn. Nhiều chỉ dẫn không nêu rõ tập nhãn. Chỉ dẫn có thể mô tả sai miền. Kết quả dựa trên quy ước của dataset, không khẳng định người đọc luôn xác định được đáp án duy nhất.
- Ghép năm sang hai mức, gộp dương thành Good và âm thành Bad, bỏ neutral. 88 lượt thuộc 44 thân. Expert theo chỉ dẫn đúng 82, theo thân đúng 0 khi chấm EM thô. Đổi nhãn dự đoán của expert thân theo cùng quy tắc thì đúng 74. Giữ dự đoán neutral là sai. Không suy ra năm mức từ nhãn hai mức.
- NLI ba sang hai chỉ giữ entailment hoặc contradiction. Hai sang ba chỉ giữ entailment vì nhãn âm RTE có thể gồm cả neutral. Bỏ nhãn không rõ. Trên 78 lượt thuộc 62 thân, mỗi phía đúng 73. Đi theo chỉ dẫn sửa bốn câu và mất bốn câu. Tổng 166 lượt chấm được trên 106 thân. 194 lượt còn lại chỉ kiểm tra hợp lệ của chuỗi. Không chấm thiếu nhãn thành sai.
- Với tất cả 360 câu, 360 và 108 lượt lần lượt sinh đúng tập nhãn chờ đợi theo quy ước. Chuỗi hợp lệ không đồng nghĩa đúng. Trên 179/180 câu ghép cùng quy ước có nhãn rõ, LoRA theo thân đúng 152 còn theo chỉ dẫn đúng 135. Lợi thế của miền là khả năng cần giữ trong mô hình.

## 5. Tái lập

Chạy từ gốc dự án với cache hiện có. Cần kho checkpoint lịch sử và [môi trường O4](../o4_direct/reproduce.md). BANKING77 dùng file CSV và hash của [id_ext](../id_ext/README.md). Các trọng số mô hình cũ giữ nguyên.

```sh
export AGWORK="$HOME/Library/Caches/sepia-ag128"
export GAP_TMP="$AGWORK" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd output/routing_benchmarks
for script in review.py pilot.py score.py screen.py retention.py
do
  "$AGWORK/venv/bin/python" "$script" || break
done
```

Các ô em trong pairs.csv là số đúng, mẫu số ở cột scored. Khi scored bằng 0, EM không xác định. Các cột valid dùng n. Tỷ lệ trong bank_steps.csv tính theo phần trăm. retention.csv chứa số đếm.

# A–H trên ba chuỗi class-incremental

[Phân tích kết quả](README.md) · [Danh sách lớp theo từng bước](results/tasks.json) · [Kiểm tra dữ liệu](source_audit.txt) · [Mã chạy](run.sh)

## Đơn vị thí nghiệm

Đầu vào là câu gốc, không thêm chỉ dẫn, tên lớp hoặc ID nhóm. Mỗi bước mở một nhóm lớp mới. Khi đánh giá, mô hình phải dự đoán trên tất cả lớp đã mở. Biết biên task và nhãn lớp khi huấn luyện. Chỉ H được nhận ID nhóm khi suy luận. Một expert trong thí nghiệm này là một head phân loại thống kê riêng cho một nhóm lớp. Các head không dùng LoRA.

| Bộ | Số bước × lớp | Train / test mỗi chuỗi | Chia dữ liệu |
|---|---|---|---|
| BANKING77 | 7 × 11 | 10.003 / 3.080 | categories.json theo [mã SEQ*](https://github.com/zzz47zzz/codebase-for-incremental-learning-with-llm/blob/cc2bf9d30e6f1324e420c41039aae251e96dd4e1/utils/dataformat_preprocess.py#L1005-L1098). |
| CLINC150 | 15 × 10 | 15.000 / 4.500 | Chỉ in-scope. [label_dict.json](clinc150_label_dict.json) theo [mã SEQ*](https://github.com/zzz47zzz/codebase-for-incremental-learning-with-llm/blob/cc2bf9d30e6f1324e420c41039aae251e96dd4e1/utils/dataformat_preprocess.py#L685-L750). |
| FewRel | 10 × 8 | 33.600 / 11.200 | 80 quan hệ, mỗi lớp 420 train, 140 dev, 140 test theo [FewRel.py](https://github.com/NLPWM-WHU/EoE-CRE/blob/6b279b251c5a124c3711eeef2e806206f893fc00/data/FewRel.py) và [main.py](https://github.com/NLPWM-WHU/EoE-CRE/blob/6b279b251c5a124c3711eeef2e806206f893fc00/main.py#L72-L110). |

Hai bộ intent dùng từng dòng train và test đã đối chiếu với [gói chính thức của SEQ*](https://github.com/zzz47zzz/codebase-for-incremental-learning-with-llm#step-2-prepare-the-dataset). Riêng BANKING77, [bảng 5 của bài](https://aclanthology.org/2024.acl-long.794.pdf) ghi 7.191 / 2.800, khác bản dữ liệu phát hành. Không sử dụng test làm dev. Run 0 là giao thức tham chiếu của tác giả. Run 1–4 xáo lớp bằng numpy.default_rng trên thứ tự categories của BANKING77 hoặc danh sách alphabet của CLINC150, giữ kích thước khối. Đây là phân tích độ nhạy với cách ghép lớp và thứ tự. Run 5 của CLINC150 chỉ để so với turn3 theo alphabet, loại khỏi mọi trung bình chính.

FewRel dùng seed 2021, 2121, 2221, 2321, 2421. Với mỗi seed, xáo chỉ số, lấy hoán vị nghịch đảo rồi chia 10 nhóm theo id2label. Khởi tạo lại RNG Python cùng seed và xáo mẫu từng lớp theo thứ tự từ điển dữ liệu của repo. Seed làm thay đổi cả split và thứ tự. Thay bốn marker bằng bốn sentinel T5 từ extra_id_0 đến extra_id_3, giữ nguyên vai trò và thứ tự chúng. Mọi router và head dùng cùng đầu vào có marker. [EoE gốc](https://github.com/NLPWM-WHU/EoE-CRE/blob/6b279b251c5a124c3711eeef2e806206f893fc00/models/EoE.py#L150-L195) có nhánh trích đặc trưng bỏ marker, backbone BERT và expert khác. So sánh ở đây chỉ khớp giao thức dữ liệu.

## Mô hình và đối chứng

Dùng encoder T5-Large đóng băng với MLX bfloat16. Đầu ra tầng cuối theo từng token được lưu float16, bao gồm EOS và loại padding. Chiều dài tối đa thực tế là 101, 49 và 106. Không cắt câu. Từng mẫu được mã hóa độc lập một lần. Cache toàn tập chỉ phục vụ mô phỏng nhiều chuỗi và chấm điểm. Dữ liệu tương lai không đi vào bất kỳ phép fit nào của chuỗi. Khi có dự đoán tính trước trên test của các nhóm chưa đến, chỉ giữ điểm của nhóm đã mở. Không cập nhật bằng test.

Với từng nhóm, fit một lần các tâm lớp và covariance gộp phần dư trong lớp theo OAS trên mean pooling toàn câu. Giữ nguyên head này cho mọi router và mọi bước tiếp theo. Router chấm điểm lớp rồi lấy nhóm của lớp thắng. Do các tập nhãn rời nhau, kết quả cuối đúng khi và chỉ khi vừa chọn đúng nhóm vừa được head trong nhóm phân loại đúng.

| Mã | Cách đọc và định tuyến | Dùng lại train cũ |
|---|---|---|
| A | Mean, cosine với tâm lớp | Không |
| B | Mean, Mahalanobis với covariance chung OAS tích lũy | Không |
| C | Mean, khoảng cách đến không gian affine PCA hạng 8 mỗi lớp | Không |
| D | Trung bình tối đa 32 vị trí đầu sau contextualization, OAS | Không |
| E | Học một query attention ở bước 1 rồi đóng băng. Thêm tâm và scatter OAS khi task đến | Không |
| F | Cập nhật query bằng task hiện tại, giữ tâm và scatter cũ tại lúc học | Không |
| G | Học lại attention từ đầu trên toàn bộ train đã mở, tính lại thống kê | Có |
| H | Ép đúng nhóm, cùng head | ID thật |
| J | Logistic đa lớp học chung tại từng bước, whiten bằng Cholesky của OAS rồi chia 32, C = 10 | Có |
| Ent / Pair | FewRel. Trung bình hai vector span hoặc nối theo thứ tự chủ thể, đối tượng. Sau đó OAS | Không |
| JEnt / JPair | Logistic như J trên Ent hoặc Pair, chỉ chấm cuối | Có |
| Mark / Diff | FewRel. Trung bình bốn vị trí marker hoặc hiệu span chủ thể trừ span đối tượng, 1.024 chiều | Không |

Không gian con C là baseline PCA theo lớp. Pair dùng 2.048 chiều so với 1.024 chiều ở Ent. Sự khác biệt có thể do nhiều chiều hơn và giữ được vai trò. B cộng scatter và số mẫu từng bước. Ở cuối, mã kiểm tra covariance cùng toàn bộ dự đoán lớp với bản gộp train một lần dùng sklearn OAS. Các tâm dùng cùng mẫu mỗi lớp. Đối chứng J còn được fit lần hai theo thứ tự mẫu và ánh xạ nhãn khác. Hai bản lệch 2 dự đoán trên 11.200 câu của FewRel seed 2221, chênh một câu đúng. Các chuỗi khác trùng toàn bộ. Báo bản fit theo từng prefix trong joint_*.

E, F, G dùng seed 7, 27, 47 trên mỗi chuỗi. Điểm attention là tích vô hướng của một query 1.024 chiều và hidden state từng token đã chia độ lệch chuẩn từng chiều trên token train bước 1, rồi chia 32. Softmax trên vị trí hợp lệ. Trừ trung bình không đổi softmax. Giá trị gộp là hidden state gốc. Học bằng cross-entropy với bộ phân loại tuyến tính tạm thời trên vector chuẩn hóa L2 nhân 16. Mỗi lần fit dùng 48 bước Adam, batch 32 có hoàn lại, learning rate 0,03 cho query và 0,01 cho bộ phân loại. Bỏ bộ phân loại và reset optimizer sau fit. Cả ba bắt đầu giống nhau. F tiếp tục từ query trước. G khởi tạo lại. Cấu hình này khác turn3 về ngân sách, phép chiếu và chuẩn hóa.

Hai đối chứng bổ sung ở cuối chuỗi dùng train cũ. **G matched** tăng số bước của lần fit cuối lên 48 nhân số task để bằng tổng số cập nhật F. **F refreshed** giữ đúng query F cuối và đưa toàn bộ train qua cùng query để tính lại tâm và scatter. Cả hai chỉ dùng để chẩn đoán.

## Các đại lượng và phép can thiệp

- **ID** đo đúng nhóm. **end** đo đúng nhãn sau head. **flat** lấy lớp có điểm router cao nhất, không qua head. Với H, flat chính là kết quả ép nhóm. **later_flat** chỉ xét lớp từ task 2 trở đi sau khi tất cả đã được thêm tâm. Đây là khả năng chuyển của pooling, không phải zero-shot.
- **Drop** dùng đúng mẫu test của các task trừ task cuối. So accuracy mỗi mẫu lúc vừa vào với lúc kết thúc. Dùng scorer cuối, trước tiên chỉ cho phép các ứng viên ban đầu, sau đó mở các ứng viên còn lại. **rescoring** và **added_candidates** là hai chênh lệch theo thứ tự này. Có thể đổi kết quả nếu đảo thứ tự can thiệp. Với scorer cố định, mở thêm lớp có thể đổi quyết định. Với scorer được cập nhật, có cả câu mất và câu cứu được.
- **Gần và ngẫu nhiên** dùng B cuối, chọn mẫu mà head và B đều đúng trên tập ứng viên lúc lớp vào. Cần ít nhất hai nhóm tương lai. Thêm đúng một nhóm. Nhóm gần nhất chứa tâm lớp có cosine cao nhất với tâm lớp đích trên train. Mốc ngẫu nhiên là kỳ vọng chính xác trên mọi nhóm có thể thêm, gồm cả nhóm gần nhất. Báo tỷ lệ mẫu bị mất. Dùng nhãn thật để thiết kế phép thử sau huấn luyện.
- **Đổi cách đọc theo đối thủ** so B với một view khác. Giữ cố định scorer cuối của mỗi view, chỉ xét các lớp từ bước 2 đến T−2, các truy vấn mà hai view đều route đúng trước can thiệp. Thay từng nhóm tương lai vào cùng một vị trí. Một mẫu có đảo chiều nếu có nhóm chỉ B đúng và một nhóm khác chỉ view kia đúng. Chỉ xét ID. Thay đổi nhận dạng đối thủ trong cùng kích thước pool, không sinh câu nhân tạo.
- **Khả năng lặp lại trên test** dùng dev FewRel và giữ riêng 20% train từng lớp sau task 1 cho intent, fit lại OAS sau khi bỏ phần này. Query E chỉ học từ task 1. So chọn view thắng trên dev theo lớp cũ với chọn theo lớp cũ và nhóm mới. Hòa thì chọn B. Chấm trên test, lấy trung bình đều trên các lựa chọn nhóm tương lai của mỗi mẫu. Thêm đối chứng hoán vị lựa chọn trong cùng lớp cũ bằng kỳ vọng chính xác. Đây là phép thử thuận lợi vì cho biết lớp neo và đối thủ khi chọn view. Nó không phải router khả dụng lúc inference. Điều kiện cả hai cùng đúng ban đầu loại những ca khó từ trước. Thước đo có thể chạm trần, không đo trực tiếp mutual information.
- **Thống kê** lấy trung bình ba seed attention trong từng chuỗi trước khi tính trung bình và độ lệch chuẩn mẫu trên năm chuỗi. Không coi 15 lần là 15 bộ test độc lập. Khoảng mô tả cho J trừ B lấy chênh lệch đúng/sai ghép cặp, trung bình theo nhãn gốc qua năm chuỗi, bootstrap 10.000 lần theo nhãn với seed 2026. Đây là độ nhạy với tập lớp đã quan sát, không bao hàm bất định do huấn luyện lại hay phụ thuộc giữa các lớp.

## Tái lập trên máy này

Chạy `bash output/routing_ah/run.sh` từ gốc dự án. Đặt `REENCODE=1` để tạo lại cache. Mã dùng môi trường và checkpoint sẵn có của [ag128](../ag128/t5mlx.py), cache mặc định ở `~/Library/Caches/sepia-ag128/ah`. Python 3.11.13, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.8.0, mlx 0.33.0, torch 2.16.0, tokenizers 0.22.2, clang++ trên Apple Silicon. Nhân attention CPU được đối chiếu cả forward và gradient với PyTorch. Mã [seq_data.py](seq_data.py) dùng riêng để đối chiếu dữ liệu phát hành, chạy từ thư mục này với AGWORK đã đặt.

JPair, Mark, Diff, G matched, F refreshed và kiểm tra theo đối thủ là các phân tích bổ sung mang tính thăm dò. Không chọn cấu hình A–H theo test.

Các bảng CSV trong results dùng đơn vị %, chênh lệch dùng điểm phần trăm. File .npz lưu chỉ số mẫu test, nhãn thật, dự đoán head khi ép đúng nhóm và lớp được router chọn theo thứ tự lớp của chuỗi, đánh số từ 0. Các dòng step dùng chỉ số từ 1. Giá trị seed −1 là phương pháp xác định. Với intent, order_seed 0 chỉ thứ tự gốc và 5 chỉ thứ tự alphabet bổ sung của CLINC150.

# Chọn LoRA cũ để dạy student mới với tối đa một lần gọi expert

**Kết luận nghiên cứu.** Có thể xếp hạng các LoRA cùng backbone theo tác dụng dự kiến của một bước distillation mà không chạy từng teacher. Điểm này dự báo khá tốt tác dụng ngắn hạn trong pilot. Chưa có bằng chứng đủ mạnh để khẳng định student học được kiến thức riêng của expert cũ, cải thiện accuracy lâu dài hoặc tiết kiệm thời gian trong mọi cấu hình.

## 1. Thiết kế tối thiểu

Khi task mới đến, ta có backbone đóng băng W₀, các cập nhật LoRA Δᵢ lưu riêng và student mới có tham số θ. Mọi teacher dùng chung backbone, tokenizer, vị trí ma trận được thích nghi và không gian đầu ra với student. Các ma trận có thể khác rank. Phép thử chưa áp dụng cho teacher API hộp đen, khác backbone hoặc không thể truy cập trọng số. Không đọc lại ví dụ task cũ.

**Đại lượng cần dự báo.** Sau khi student học một bước trên batch A với teacher i, loss có nhãn trên một batch B khác của task mới sẽ giảm bao nhiêu so với học A chỉ bằng nhãn? A và B đều lấy từ train hiện tại. B tham gia quyết định học nên phải có một tập C riêng để đánh giá.

**Câu hỏi ở cấp teacher.** Với một teacher giả định W, cho student học thử một bước SGD trên A bằng CE với nhãn và KL từ phân phối teacher sang student. Gọi loss trên B sau bước giả lập đó là F(W). Đặt câu hỏi một lần tại backbone chưa gắn adapter. Nếu được thay đổi một lượng rất nhỏ trong trọng số teacher, hướng nào giúp student học tốt hơn trên B?

Hai dòng toán cho phần cốt lõi, với tích vô hướng cộng trên các ma trận được gắn LoRA.

    Q = − gradient theo W của F(W) tại W₀
    điểm(i) = loss_B(sau bước CE) − F(W₀) + ⟨Q, Δᵢ⟩

Đây là xấp xỉ Taylor bậc nhất theo **trọng số teacher**, không phải cam kết về accuracy sau huấn luyện. Hạng chung ở đầu đưa quyết định về thang đo so với CE. Khi student bắt đầu đúng bằng backbone và KL có cùng nhiệt độ, gradient KD của teacher nền bằng 0, nên hạng chung bằng 0. Khi student đã thay đổi, cần tính lại hạng này nếu muốn so với việc từ chối KD. Khi mọi điểm đều không dương, dùng CE.

**Chi tiết quan trọng khi lập trình.**

1. Dùng một biến nhiễu cộng vào ma trận hiệu dụng của teacher tại giá trị 0. Tạo hai biến LoRA A và B cùng khởi tạo 0 sẽ làm đạo hàm biến mất. Tách đồ thị của tham số teacher và student. Cho phép lan truyền ngược xuyên qua bước cập nhật giả lập của student.
2. Với Δᵢ = sᵢ Bᵢ Aᵢ, tính điểm ở từng lớp bằng `sᵢ * sum((Q @ Aᵢ.T) * Bᵢ)`. Không cần dựng ma trận đầy đủ của từng LoRA và không forward teacher cũ nào để xếp hạng. Không thay tích vô hướng bằng cosine vì độ lớn của thay đổi là một phần của xấp xỉ.
3. Chỉ gọi teacher được chọn trên A. Khi triển khai theo từng bước, có thể kiểm tra lại cùng tiêu chuẩn bằng đầu ra thật vừa thu được. Nếu loss trên B sau bước KD thật cao hơn hoặc bằng sau bước CE, dùng bước CE. Không cần truy vấn thêm teacher nhưng phải tính thêm trên student. Mỗi lần quyết định tối đa một teacher cũ. Khi chọn một lần cho cả task thì một teacher được dùng nhiều lần, hoặc cache soft targets của task hiện tại nếu giao thức cho phép.
4. Sau training, loại bỏ mọi batch, logits và gradient tạm. Inference vẫn dùng router để gọi student như bình thường. Đóng băng expert cũ không bảo đảm router không đổi hướng các câu hỏi cũ.

[Hàm tính truy vấn](query.py) và [quyết định online](online.py) là hai phần triển khai chính. Ví dụ tổng hợp [toy.py](toy.py) cho hai teacher giải đúng hai hướng độc lập và có cùng CE tổng. Hai student bắt đầu cho cùng xác suất nhưng mỗi student chỉ cập nhật được một hướng. Điểm chọn đúng teacher khác nhau cho hai student. Đây là một ca kiểm thử biết trước đáp án.

### Tại sao không dùng thẳng gradient task?

Chấm Δᵢ bằng gradient CE theo trọng số của backbone ước lượng việc gắn một phần adapter đó có giúp **mô hình trả lời** tốt hơn không. Q đi qua bước học của student nên còn phụ thuộc vào những tham số student được phép thay đổi. Một teacher có thể dự đoán đúng nhờ một kỹ năng mà student hiện không hấp thụ được. Nếu hai cách xếp hạng trùng nhau và chất lượng không khác, nên dùng cách rẻ hơn.

Không thể đảm bảo nhận diện đúng teacher tốt nhất cho LoRA hữu hạn chỉ bằng một tuyến tính hóa tại W₀. Điểm có thể sai khi adapter lớn, khi logits bão hòa hoặc khi thứ tự teacher đảo sau nhiều bước. Đạo hàm đúng tại biên độ 0 không đồng nghĩa với ước lượng đúng tại biên độ 1. Thay SGD bằng Adam cũng làm đổi hàm F.

## 2. Novelty cần bảo vệ

- [MetaDistil, ACL 2022](https://aclanthology.org/2022.acl-long.485/) đã dùng phản hồi từ student sau một bước học để tối ưu teacher.
- [GRACE, ICLR 2026](https://arxiv.org/abs/2511.02833) đã dùng gradient student để chấm độ phù hợp của teacher dựa trên dữ liệu do teacher sinh. [TreeLoRA, ICML 2025](https://proceedings.mlr.press/v267/qian25b.html) đã dùng quan hệ gradient cho CL.
- [Decoupled Knowledge Distillation, CVPR 2022](https://arxiv.org/abs/2203.08679) phân biệt thông tin ở nhãn đúng và giữa các nhãn khác. [Δ-MOPD](https://arxiv.org/abs/2610.10460) tách thay đổi do teacher học thêm khỏi nền khi tạo target, với phân công teacher cố định.

**Giả thuyết hẹp.** Vì mọi teacher chỉ khác nhau ở các cập nhật LoRA, có thể tính một lần hướng thay đổi teacher mà student hấp thụ được rồi dùng hướng đó để truy vấn cả thư viện, trước khi gọi teacher. Điểm cần chứng minh là lợi ích của việc dự báo **khả năng dạy student cụ thể dưới ngân sách gọi teacher**, so với độ gần input, độ chính xác teacher và gradient trực tiếp. Không khẳng định là phát minh đầu tiên. Kết quả hiện tại chưa đủ để bảo vệ một paper chỉ dựa vào bộ chọn này.

## 3. Pilot đã chạy

[Backbone Google BERT nhỏ](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2), 2 layer, hidden size 128. Gắn LoRA rank 4 vào hai ma trận FFN ở block cuối. Dùng head MLM đóng băng, dự đoán từ vị trí MASK với danh sách từ nhãn của task hiện tại. Tắt dropout, cắt chuỗi ở 64 token. [prepare.py](prepare.py) kiểm tra suffix ở token MASK cho cùng hidden state với block gốc. Activation của prefix đóng băng được cache riêng để thực nghiệm CPU. Đây là tối ưu của harness, learner khi chọn teacher chỉ nhận dữ liệu hiện tại và các LoRA, đối chứng centroid nhận thêm các tâm đã tính. Không lưu dữ liệu từng mẫu trong các CSV.

Chỉ dùng train.json. Loại trùng văn bản chính xác trước tokenizer, chưa loại trùng nghĩa hoặc input giống nhau sau truncation. Đây là phép thử chuyển giao vào task cuối từ một bank cố định. Không huấn luyện cả chuỗi SigRoute, không đo forgetting và không đánh giá sinh tự do. So các phương pháp ở cùng số mẫu và bước, chưa khớp FLOPs. Các seed dùng lại dữ liệu. Không xem là nhiều task độc lập.

### 3.1. Chọn một lần trên bài nhị phân

IMDb, SST-2, Amazon, Yelp, BoolQ, RTE, WiC, QQP. Amazon và Yelp bỏ neutral và gộp còn hai cực. Nhãn đích dùng bad/good hoặc no/yes. Mỗi lượt lấy bảy task khác làm nguồn, 512 mẫu cân bằng mỗi nguồn, Adam 0,003 trong sáu epoch. Student có 64 mẫu mới cân bằng, chia 32 mẫu A và 32 mẫu B. Bước đầu chỉ học A, 15 bước sau học cả 64. Student dùng SGD 0,025, CE + KL hệ số 1, nhiệt độ 1. Tập audit C có 512 mẫu không tham gia chọn. 8 đích × 5 seed. Chỉ nhánh audit riêng mới chạy tất cả teacher để đo thứ hạng thật.

Kiểm tra đạo hàm bằng sai phân trung tâm ở ±0,0001 trên 56 cặp. Sai số tuyệt đối tối đa 1,36 × 10⁻⁹. Đây là kiểm tra mã.

| Bộ chọn | Tương quan hạng sau 1 bước | Chọn đúng top 1 | Tương quan sau 16 bước | Chọn đúng top 1 |
|---|---:|---:|---:|---:|
| Truy vấn qua bước KD | 0,763 | 29/40 | 0,569 | 12/40 |
| Gradient CE trực tiếp | 0,852 | 25/40 | 0,603 | 14/40 |
| Cosine tâm activation | 0,719 | 19/40 | 0,506 | 18/40 |
| Accuracy của chính teacher trên mẫu mới | 0,377 | 10/40 | 0,262 | 10/40 |

Thứ hạng thật được tính theo CE của student trên C, trong bảy teacher cũ. Bảng đếm top 1 trước lựa chọn từ chối. Selector thực từ chối 1/40 lượt. Trung bình accuracy cuối của truy vấn 53,89%, CE 54,09%, cosine 53,74%. Các teacher yếu, trung bình chỉ đạt 52,39% accuracy trên 64 mẫu đích khi dùng trực tiếp. Kết quả ở [outcomes.csv](outcomes.csv) và [rankings.csv](rankings.csv).

### 3.2. Quyết định lại theo từng bước

Đổi năm seed và luân phiên A/B qua 16 bước, mỗi bước chỉ cập nhật trên 32 câu của một nửa. Nửa còn lại làm probe và được tái sử dụng. C vẫn độc lập. Không gộp với thí nghiệm 3.1.

| Phương án | Loss trung bình qua các bước ↓ | Loss cuối ↓ | Accuracy cuối ↑ |
|---|---:|---:|---:|
| CE | 0,7530 | 0,7209 | 54,62 |
| Truy vấn một lần | 0,7404 | 0,7288 | 54,03 |
| Truy vấn mỗi bước | 0,7375 | 0,7250 | 54,22 |
| Truy vấn và kiểm tra lại bằng teacher thật | 0,7328 | 0,7174 | 54,32 |
| Gradient trực tiếp với cùng kiểm tra | 0,7326 | 0,7170 | 54,39 |
| Cosine với cùng kiểm tra | 0,7361 | 0,7177 | 54,38 |
| Giữ lịch chọn, xáo soft target trong cùng nhãn | 0,7327 | 0,7170 | 54,38 |

Trong 640 bước, phương án truy vấn có kiểm tra gọi 622 teacher trên từng batch và chấp nhận 353 lần. Xáo có cùng lịch chấp nhận nên chỉ kiểm tra nội dung của logits sau lựa chọn. Không loại được thông tin từ lịch chọn. [Dữ liệu từng lượt](online.csv) và [từng bước](trace.csv).

### 3.3. Teacher đã truyền thông tin gì?

- [conditional.py](conditional.py) dùng chênh lệch giữa hai bước KD, một bước với đầu ra thật và một bước thay đầu ra bằng trung bình cùng nhãn. Trừ phần tương ứng ở backbone để đo hiệu ứng của LoRA. Tương quan trên C sau một bước là 0,563, sau 16 bước còn −0,044. Khi buộc chọn một teacher, accuracy cuối trung bình bằng nhau ở 54,35% giữa logits thật và trung bình cùng nhãn. [Kết quả](conditional.csv).
- [crossover.py](crossover.py) dùng hai student khác ma trận A ngẫu nhiên được giữ cố định, chỉ học B, cùng số tham số và logits ban đầu. Trong 40 cặp, chỉ 2 cặp chọn khác teacher. Đổi teacher giữa hai student gần như không ảnh hưởng trung bình. Chưa thấy lợi ích rõ từ lựa chọn riêng cho từng student trên pilot này. [Kết quả](crossover.csv).

### 3.4. Nhiều lớp và thông tin về các đáp án sai

Trên bài nhị phân, giữ xác suất nhãn thật cũng xác định toàn bộ phân phối. Vì vậy [multiclass.py](multiclass.py) dùng bốn đích gồm AG News, bốn nhóm Yahoo có chủ đề gần tương ứng, Amazon và Yelp năm mức. Năm nguồn mỗi lượt gồm ba miền còn lại, DBpedia và MNLI. Các teacher được gắn lên cùng mô hình và đọc logits theo bộ từ nhãn của đích. Cách ánh xạ Yahoo/AG News là lựa chọn thăm dò, không khẳng định hai hệ nhãn giống hoàn toàn. Mỗi nguồn có 128 mẫu mỗi lớp. Task đích dùng 16 mẫu mỗi lớp chia đều A/B, mỗi lớp có 128 mẫu audit. 4 đích × 5 seed. Thử cùng 16 bước như mục 3.1.

| Phương án | Loss cuối ↓ | Accuracy cuối ↑ |
|---|---:|---:|
| CE | 1,3480 | 40,18 |
| Teacher nền | 1,4245 | 38,89 |
| Teacher ngẫu nhiên, kỳ vọng đều trên năm nguồn | 1,4100 | 39,41 |
| Truy vấn qua bước KD | 1,3447 | 40,60 |
| Cosine hoặc gradient CE trực tiếp | 1,3432 | 41,13 |
| Teacher đã chọn, xoay xác suất giữa các nhãn sai | 1,3386 | 40,97 |
| Teacher đã chọn, giữ p đúng và chia đều phần sai | 1,3363 | 41,23 |
| Teacher đã chọn, p đúng trung bình theo lớp và phần sai đều | 1,3371 | 41,25 |
| Soft target đều mọi lớp, không teacher | 1,3411 | 40,68 |

Đối chứng xoay thử tất cả dịch vòng khác 0 trên các nhãn sai rồi lấy trung bình, giữ nguyên p đúng và entropy của từng ví dụ. Đối chứng trung bình theo lớp giữ riêng từng nửa A/B, vẫn lấy thông tin từ teacher. Không thể suy ra một teacher-free baseline bất kỳ sẽ làm được như vậy. Các đối chứng được thêm theo diễn biến nghiên cứu nên cần kiểm chứng lại trên dữ liệu khác. Kết quả không ủng hộ việc quy lợi ích cho thông tin chi tiết về đáp án sai trong pilot này.

Sau 16 bước, hệ số Spearman trung bình giữa thứ hạng dự báo và thứ hạng theo CE độc lập lần lượt là 0,660 với truy vấn, 0,350 với cosine và 0,545 với gradient trực tiếp. Cả ba chọn đúng top 1 ở 16/20 lượt. Cosine và gradient trực tiếp chọn trùng teacher 20/20. Xếp đúng cả danh sách chưa chắc giúp chọn phần tử đầu tốt hơn. [Điểm student](multiclass.csv) · [Từng teacher](multiclass_rankings.csv).

## 4. Chi phí và điều kiện dừng

[Tính thời gian CPU](time_cpu.py) trên một luồng, batch 32 mẫu, đã cache prefix, chỉ tính phần trainable suffix, 3 lần chạy làm nóng và median 15 lượt. Bảy adapter thật, nhân bản trọng số để đo tải 32 và 128. Không phải GPU benchmark hay đánh giá chất lượng khi mở rộng.

| Số ứng viên | Truy vấn + một teacher (ms) | Forward tuần tự tất cả (ms) | Thử cập nhật student với từng teacher (ms) |
|---:|---:|---:|---:|
| 7 | 2,34 | 0,56 | 3,97 |
| 32 | 3,40 | 2,73 | 18,18 |
| 128 | 5,73 | 10,54 | 72,29 |

Chạy tất cả forward chỉ cho logits, thử cập nhật còn tính tác dụng lên student. Hai cột đối chứng trả lời hai câu hỏi khác nhau. Phương pháp đề xuất cần graph để đạo hàm qua bước học, teacher nền và forward trên probe. Nó phải đọc các cập nhật cũ và chấm từng ứng viên, vẫn tuyến tính theo số teacher. Q trong code có kích thước ma trận trọng số ở các lớp liên quan, còn đắt khi áp dụng cho LLM. Khi mở rộng cần xử lý theo layer, đo peak VRAM, throughput, thời gian đến cùng mức điểm và so với chạy các teacher theo batch. [Timing](timing.csv).

**Quyết định.** Trước khi mở rộng, xác minh một teacher có ích tồn tại. Trên một bank nhỏ gồm các LoRA đã thể hiện năng lực, so đường học của student dùng teacher tốt nhất chọn bằng validation với CE, teacher nền, cosine, gradient trực tiếp và đối chứng giữ p đúng. Đánh giá trên tập thứ ba. Nếu ngay cả chọn teacher tốt nhất cũng không khác đối chứng, dừng hướng xếp hạng và nghiên cứu tín hiệu cần chuyển. Nếu có dư địa, đo xem truy vấn dự đoán được chênh lệch đó khi thay student và giữ nguyên input hay không. Báo cả số mẫu mới và tổng FLOPs để đạt cùng chất lượng.

## 5. Tái lập

Từ thư mục sepia, chạy `bash output/forward_kd/reproduce.sh`. Cần uv, curl, shasum và truy cập model công khai của Google. [Script](reproduce.sh) tạo môi trường Python tạm, kiểm tra SHA-256 của trọng số safetensors, tokenizer và cấu hình, chạy lại các ca thử, ghi đè CSV cùng thư mục. Các bảng chỉ lưu số tổng hợp theo lượt hoặc theo bước. Cache tạm do script tạo được xóa khi kết thúc. Thời gian chạy thay đổi theo phần cứng.

[Tóm tắt pilot](summary.py) · [Chương trình chính](pilot.py) · [Kịch bản online](online.py) · [Đối chứng điều kiện](conditional.py) · [Đổi student](crossover.py) · [Đối chứng nhiều lớp](multiclass.py).

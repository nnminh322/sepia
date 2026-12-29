# SigRoute còn giả thuyết nào đáng kiểm chứng?

**Quyết định sau khi chạy thêm thí nghiệm.** Tôi rút lại khuyến nghị trước đây về việc đặt tính bất biến của router và khả năng sửa lỗi định tuyến ở trung tâm bản nộp lại. Với bằng chứng hiện tại, chưa nên nộp lại dưới dạng một thuật toán routing. Phần có tín hiệu nhất là năng lực của expert mới sau huấn luyện. Vẫn cần xác định bao nhiêu đến từ lịch sử học.

[Meta-review](../../submission/sigroute_openreview_reviews.md#L30) yêu cầu đối chứng đủ mạnh, tính thực tế của giả định phân tách task và so sánh chi phí. [XnXF](../../submission/sigroute_openreview_reviews.md#L93) hỏi cụ thể liệu training có tác dụng nhờ giảm thiệt hại khi route sai hay nhờ regularization hoặc transfer. Hai câu hỏi có thể kiểm tra riêng.

## 1. Sáu lỗi thực sự nói lên điều gì?

Đây là dự đoán ngoài fold trên **train** của Long Sequence, T5-Large. Chia ba fold theo hash vector, giữ các vector trùng nhau trong cùng fold. Mỗi dòng được chấm một lần. Chưa gộp các câu gần trùng. Mỗi lần fit chỉ dùng hai fold còn lại. [Kết quả lần trước](../resubmit/evidence.md) ghi 210 lỗi cho SigRoute K=5 r=8, partition seed 42, và 6 cho Mahalanobis K=5. [Chạy lại với một tâm](cv.csv) cũng cho 6 lỗi. Với mỗi task, các budget nhỏ lấy tối đa số mẫu ghi trong bảng. OAS là ước lượng covariance có shrinkage để xử lý trường hợp ít mẫu hơn số chiều.

| Một tâm mỗi task | Số dòng fit tối đa mỗi task | Lỗi / 55.650 | Lỗi trung bình đều theo task |
|---|---:|---:|---:|
| L2 | Tất cả trong hai fold | 1.478 | 2,8815% |
| Mahalanobis, pooled full | Tất cả trong hai fold | 6 | 0,0110% |
| Mahalanobis, OAS | 128 | 12 | 0,0187% |
| Mahalanobis, OAS | 64 | 26 | 0,0386% |
| Mahalanobis, OAS | 16 | 182 | 0,2790% |

Nếu cố định expert và chỉ đưa các câu bị gán sai về đúng expert, mức tăng EM tối đa trên chính các dòng này là 6/55.650 theo micro hoặc 0,011 điểm phần trăm theo macro một tâm. Giới hạn này không áp cho test, cho một bank vừa được huấn luyện lại, hoặc cho chính sách chủ động chọn expert khác task ngay cả khi biết ID. Expert cùng task cũng có thể trả lời sai.

Covariance dùng chung cho phép biến mỗi tâm thành một vector trọng số và một độ lệch. Chấm query bằng nhân ma trận, xem [discriminant](fit.py). Khi thêm task, có thể cộng scatter mới vào tổng, không cần giữ mẫu cũ. Cần tính lại trọng số chung, có chi phí lưu ma trận 1.024 × 1.024, điểm cũ thay đổi được và số tâm vẫn tăng. Đây là đối chứng về độ chính xác trên cùng feature. Chưa đo độ trễ. Bộ nhớ của 15 LoRA vẫn còn nguyên.

[Số EPI-style 380 lỗi trong rebuttal](../../submission/sigroute_openreview_reviews.md#L150) dùng giao thức khác. Cần xác minh lại split, cách tính covariance và mã chạy trước khi so sánh. Không thay số của bài bằng 6.

## 2. Giữ nguyên LoRA, đổi router, giải mã thật

Dùng 15 LoRA của Long O4 seed 7, mỗi adapter rank 8, alpha 32. Lấy 48 dòng mỗi task trong test.json cục bộ, bỏ trùng nguyên văn với train cùng task, trùng trong tập chọn và nhãn rỗng hoặc dấu gạch ngang. Seed chọn mẫu là 202612 cộng chỉ số task từ 0. Cố định bank. Tính lại router từ cache train, giải mã greedy, độ dài nguồn 512, tối đa 50 token mới. Ở đây đúng ID là ép chọn LoRA cùng task. Cột EM ghi **số câu đúng**.

| Prompt gốc, 15 task | Sai ID / 720 | Đúng EM / 720 |
|---|---:|---:|
| Cấp đúng ID | 0 | 605 |
| Mahalanobis, 1 tâm | 0 | 605 |
| Mahalanobis, 5 tâm | 0 | 605 |
| Mahalanobis, tâm theo lớp | 0 | 605 |
| SigRoute, 5 cụm, rank 8 | 2 | 604 |
| SigRoute, 5 cụm, rank 0 | 4 | 602 |
| Mahalanobis, 1 tâm trên trung bình embedding token đầu vào, bỏ encoder của router | 6 | 602 |

Cả hai router 5 cụm dùng cùng tâm k-means, kiểm tra bằng assert. Covariance gộp quanh từng tâm, chọn tâm gần nhất. Đối chứng theo lớp dùng nhãn train. Tra chính xác instruction theo chuỗi thô đã [nhận diện toàn bộ 70.861 dòng Long](../prompt_audit/README.md). Đối chứng TF-IDF dòng đầu ở [bảng chi tiết](results.csv) là bộ so khớp gần đúng khác, có thể nhầm khi thiếu instruction. Việc tra chính xác thành công cho thấy benchmark cho phép một đường tắt. Chưa xác định phần tín hiệu mỗi router thực tế lấy từ instruction.

**Kiểm tra khi thay instruction.** Giữ nguyên nội dung của 48 câu trong mỗi task thuộc ba cặp MNLI/CB, IMDb/SST-2 và Yelp/Amazon. A, B là hai cách viết thủ công theo task. Bản chung dùng một câu lệnh cho mỗi cặp có cùng tập nhãn. Các prompt này có thể thay đổi độ rõ của yêu cầu, nhất là khi ghi rõ nhãn. Cả router lẫn expert đều nhìn phiên bản thay đổi. Mỗi ô là số sai ID / số câu trả lời đúng trên **288**. Ba hàng biến đổi dùng lại cùng mẫu.

| Instruction | Đúng ID bắt buộc | Mahalanobis 1 tâm | Mahalanobis 5 tâm | SigRoute r=8 |
|---|---:|---:|---:|---:|
| Gốc | 0 / 247 | 0 / 247 | 0 / 247 | 1 / 247 |
| A | 0 / 250 | 12 / 247 | 3 / 249 | 25 / 244 |
| B | 0 / 248 | 23 / 244 | 4 / 248 | 19 / 242 |
| Chung | 0 / 249 | 27 / 246 | 13 / 248 | 26 / 245 |

Tổng ba phiên bản, 20 lượt sai ID của Mahalanobis 5 tâm đều trên MNLI/CB, trong đó 16 sang RTE. So với cấp đúng ID ở cùng prompt, mất 3 câu đúng và sửa được 1. SigRoute có 70 lượt sai ID, mất 19 và sửa 3. Khi chỉ thay instruction cho router và giữ prompt gốc cho expert, chênh lệch ròng so với cấp ID lần lượt là −3 và −18 trên 864 lượt. Cách đọc hai phép đo ở [results.csv](results.csv) là các cột `both_*` và `fixed_*`. Hậu tố `lost` đếm đúng→sai, `fixed` đếm sai→đúng.

## 3. Điểm router cũ bất biến có bảo vệ đáp án cũ?

Dựng lại từng prefix O4, chỉ fit thống kê từ task đã tới. So câu trả lời của expert được chọn trước và sau mỗi lần thêm task. Đối với SigRoute, có thể lấy các cột đầu của ma trận điểm đầy đủ vì từng cột chỉ dựa trên thống kê riêng. Với Mahalanobis tính lại covariance từng bước. Ở prompt gốc của sáu task, không có thay đổi trạng thái đúng/sai qua 2.352 lượt so trên mỗi router.

| Ba biến thể, 7.056 lượt so mỗi router | Đổi expert | Đúng→sai | Sai→đúng | Từng sai ID / 864 | Sai ID cuối / 864 |
|---|---:|---:|---:|---:|---:|
| Mahalanobis 1 tâm | 214 | 24 | 14 | 110 | 62 |
| Mahalanobis 5 tâm | 156 | 16 | 14 | 70 | 20 |
| SigRoute r=8 | 68 | 19 | 4 | 70 | 70 |

Trong 156 lần đổi của Mahalanobis 5 tâm, 54 lần chuyển sang expert vừa thêm gây 12 lần mất và 0 lần sửa. 102 lần chuyển giữa hai expert cũ gây 4 lần mất và **14 lần sửa**. Do đó đóng băng thứ hạng cũ có thể chặn cả đường phục hồi. Hai router 5 cụm đều từng sai ID trên 70 phiên bản, không nhất thiết cùng 70 phiên bản. 11 phiên bản của Mahalanobis đúng EM lúc task vừa đến, từng sai rồi lại đúng ở cuối. SigRoute có 1 phiên bản như vậy. Đo cả quá trình có giá trị, nhưng ở đây không quan sát được lợi thế của SigRoute về số lần làm mất câu trả lời đúng.

16 lần mất của Mahalanobis 5 tâm liên quan 9 input gốc. Riêng thêm CB sau MNLI đã chiếm 10 lần mất trên 6 input. Đây là tín hiệu tập trung, chưa đủ cơ sở xây cả phương pháp. Số lần đổi theo thời gian lấy mốc là expert thắng ở bước trước. Bảng cuối chuỗi lấy mốc là expert cùng task. Hai mốc giải thích vì sao số đếm khác nhau. [Lịch sử](history.csv) · [Các lần đổi](switches.csv) · [Tổng hợp](transitions.csv).

## 4. Có tín hiệu nào ở khâu chọn teacher?

**Số cũ.** Trong [rebuttal Long O4](../../submission/sigroute_openreview_reviews.md#L484), Base → Geometry → Full đạt 80,23 → 80,78 → 81,47 AP. Khi ép dùng đúng task, dãy số là 80,38 → 80,89 → 81,56. Trong +1,24 điểm, +1,18 vẫn còn khi bỏ bài toán nhận diện task. Trong riêng bước thêm KD, +0,67 trên +0,69 vẫn còn. Đây là phân rã số làm tròn. 0,06 điểm là mức giảm khoảng cách ròng đến oracle, không phải ước lượng nhân quả của hiệu quả sửa lỗi. [Ba seed trong phản hồi](../../submission/sigroute_openreview_reviews.md#L385) cho Full hơn Geometry 0,68 điểm trung bình, đáng kiểm tra độc lập. Các con số này do tác giả báo, khác seed của phép đo dưới đây.

**Phép thử mới.** Dựng lại [bước chọn teacher](selection.py) từ cache train, O4 seed 7 và code hiện tại. Dùng rank 0, chọn đối thủ cũ có điểm cao nhất, bỏ qua mẫu nếu cặp không đạt overlap 0,8. Đối chiếu số cặp qua ngưỡng với train.log từng bước và kiểm tra assignment ở 32 vị trí mỗi task với controller của repo. Đây là phép tính lại trên embedding đã cache, chưa truy vết gradient của lần train gốc.

- Trong 14 task sau task đầu, WiC, COPA, IMDb và SST-2 không có cặp đủ điều kiện. CB, QQP, BoolQ và Yelp chỉ dùng một teacher trên các mẫu được chọn. Còn 6 task thực sự đổi teacher theo mẫu. [Chi tiết từng task](teachers.csv) và [105 cặp](teacher_pairs.csv).
- Mỗi task có KD lấy 60 input train khác nhau đã qua gate, chọn ngẫu nhiên theo seed cố định. Dùng 12 input chọn một teacher cố định có trung bình κ lớn nhất trong các cặp hợp lệ. So sánh trên 48 input còn lại. κ là trung bình nhân xác suất các token của nhãn thật khi teacher nhìn tiền tố đúng, có EOS. Đây là hệ số hỗ trợ nhãn mà [KD sử dụng](../../src/sigroute/expert/directed_teacher.py#L155). κ chưa bao gồm trọng số proximity, KL hoặc hiệu quả cập nhật student.
- Chạy teacher ở chế độ eval. Tổng 2.700 lượt trên 600 input, gồm backbone và toàn bộ teacher **đủ điều kiện** để có đối chứng. Chọn cố định cần chấm mỗi ứng viên trên 12 mẫu, tốn thêm chi phí khi task đến. Kết quả này chưa đáp ứng chi phí của thuật toán chọn teacher không duyệt bank. Mỗi task dùng cùng tập train để dựng thống kê, gồm các input trên. Hai phần 12 và 48 chỉ tách nhau về dùng nhãn để chọn teacher. Đây là chẩn đoán sau huấn luyện.
- Đối chứng hoán vị là kỳ vọng chính xác khi xáo teacher của 48 mẫu trong cùng task, giữ nguyên tần suất từng teacher. Cột đạt tối đa được tính khi xem nhãn và chọn ứng viên có κ cao nhất cho từng câu. Chỉ dùng để đo dư địa. Mỗi hàng lấy trung bình riêng trong task. So sánh κ giữa các teacher với cùng chuỗi đích đáng tin cậy hơn so mức tuyệt đối giữa các task có cách mã hóa nhãn khác nhau.

| Task có đổi teacher | SigRoute | Hoán vị | Cố định chọn từ 12 mẫu | Teacher cố định | Tối đa theo mẫu |
|---|---:|---:|---:|---|---:|
| RTE | 0,5253 | 0,5298 | 0,7081 | MNLI | 0,7764 |
| Amazon | 0,2690 | 0,2824 | 0,5877 | Yelp | 0,5877 |
| DBpedia | 0,0009 | 0,0009 | 0,0031 | Amazon | 0,0032 |
| AG News | 0,0052 | 0,0052 | 0,0091 | IMDb | 0,0109 |
| MultiRC | 0,6177 | 0,6013 | 0,7848 | BoolQ | 0,7848 |
| Yahoo | 0,0440 | 0,0297 | 0,1069 | AG News | 0,1080 |
| Trung bình 6 task | 0,2437 | 0,2415 | 0,3666 | | 0,3785 |

[Điểm của từng teacher](support.csv) · [Tổng hợp, gồm cả backbone và teacher ngẫu nhiên](support_summary.csv) · [Chia lại 1.000 lần](stability.csv). Khi chia lại 60 mẫu theo tỷ lệ 12/48, teacher cố định thắng SigRoute theo κ ở 1.000/1.000 lượt trên 5 task và 960/1.000 ở Yahoo. Các lần chia dùng lại mẫu, không phải seed độc lập hay khoảng tin cậy. Dữ liệu nhỏ, một thứ tự, một bank. Đặc biệt DBpedia và AG News có κ rất thấp ngay cả khi được nhìn nhãn để chọn.

**Amazon là phản ví dụ rõ nhất cho giả thuyết teacher gần nhất hỗ trợ nhãn tốt nhất.** Trong 4.921 mẫu Amazon qua gate trên train, bộ chọn giao 2.309 cho IMDb và 2.612 cho Yelp. Trên 48 câu đánh giá, bộ chọn giao 25 cho IMDb. Yelp có κ cao nhất trong hai ứng viên ở cả 48 câu. IMDb và Amazon đều xử lý sentiment nhưng trả lời bằng hai hệ nhãn khác nhau. κ thấp có thể phản ánh cách xuất nhãn. Chưa thể suy ra IMDb thiếu kiến thức về sentiment. Cũng cần kiểm tra xem gate κ đã tự loại gần hết ảnh hưởng của IMDb hay chưa. Một lợi ích có thể chỉ do KD hoạt động trên ít mẫu hơn.

## 5. Câu hỏi có thể dẫn đến bản nộp mới

[EPI](https://aclanthology.org/2023.acl-long.612.pdf) dùng tâm theo lớp với covariance gộp. [Latent-LoRA](https://arxiv.org/pdf/2607.23837) đã dùng mixture nhiều tâm và covariance chung trên Long Sequence và SuperNI, có trộn adapter mềm. Cách chọn cứng gần tâm trong báo cáo này là đối chứng riêng. [Beyond Routing Saturation](https://arxiv.org/abs/2608.01437) đã đặt vấn đề dấu hiệu task trong instruction ở multimodal CL. Chỉ thay metric, bỏ encoder hoặc phát hiện lối tắt của prompt sẽ khó tạo luận điểm riêng.

**Câu hỏi giữ lại.** Khi task ID đã được giải quyết, lịch sử có giúp một expert mới học nhanh hơn với cùng ngân sách nhãn và compute? Nếu có, tác dụng đến từ thông tin về từng câu của teacher, mức tin cậy vào nhãn đúng, hay chỉ từ regularization? Có tình huống nào lựa chọn theo từng mẫu đáng giá hơn một teacher duy nhất cho cả task?

1. Dùng Amazon và RTE làm thí nghiệm sàng lọc, MultiRC làm đối chứng có backbone mạnh. Khóa bank trước mỗi task. Khởi tạo lại **chỉ LoRA mới** ở mọi nhánh với cùng seed, batch, lịch learning rate, cách reduction và quy tắc lấy checkpoint. Dành dev riêng từ train và một bộ xác nhận mới. Không dùng các mẫu chẩn đoán làm xác nhận.
2. Đo CE, CE cùng smoothing và weighting của Geometry, KD từ backbone, KD với một teacher cố định, KD SigRoute, KD hoán vị teacher trong task. So hai nhánh chọn teacher trên cùng tập qua gate. Báo cả thiết lập đúng hệ số gốc và đối chứng chuẩn hóa cùng tổng trọng số KD trên mỗi batch. Nếu cần phân biệt tín hiệu riêng của LoRA, giữ xác suất token đúng của teacher, chia phần còn lại theo backbone trên cùng tiền tố và so với KD thật. Việc này chỉ kiểm tra vai trò của phân phối ngoài nhãn.
3. Cấp đúng task ID khi đo expert mới trước. Chấm cùng số nhãn, đường học theo token và thời gian đến cùng mức chất lượng, tính cả chọn teacher. Sau đó dùng lại một router Mahalanobis chung để đo AP và theo dõi các câu cũ. Đảo thứ tự sao cho nguồn hữu ích có mặt hoặc chưa có mặt, giữ nguyên ngân sách và expert đối chứng. Xác nhận trên các cặp chưa khảo sát và nhiều seed.
4. Nếu teacher hoán vị hoặc cố định tương đương SigRoute, bỏ claim chọn đối thủ theo mẫu. Nếu teacher từ lịch sử thua hoặc ngang CE, smoothing hay backbone ở ngân sách phù hợp, dừng hướng transfer này. Nếu lịch sử thắng nhưng teacher cố định đã đủ, một bài về chọn nguồn cấp task chỉ đáng làm khi đánh bại được calibration ít mẫu về chất lượng hoặc chi phí trên nhiều miền. Nếu hiệu ứng tập trung ở quy ước nhãn, thay cách viết nhãn trong khi giữ ý nghĩa task để kiểm tra độ bền. Chưa thể nhận novelty trước bước này.

**Giới hạn có thể ảnh hưởng quyết định.** Trên bản dữ liệu cục bộ, dev.json trùng test.json từng byte và đường train có thể giữ checkpoint tốt nhất. [Kiểm tra lần trước](../resubmit/evidence.md) còn nêu vấn đề về FT. Cần xử lý trước khi đưa số vào paper. Mẫu 720 không phải một test độc lập được khóa trước. Không suy rộng sang toàn test, TRACE hoặc LLaMA. Các phép thử không huấn luyện lại student.

## 6. Kiểm tra và tái lập

Kiểm tra số đã lưu bằng Python chuẩn từ thư mục repo. Hai lệnh đầu không cần model, NumPy hay cache.

```bash
python3 output/gap_audit/audit.py
python3 output/gap_audit/stability.py
```

Kiểm tra [45 điểm neo](alignment.csv) cho sai số L2 tương đối tối đa 0,000016 giữa lần encode mới với cache train. [672/672 đáp án](old_check.csv) khi ép đúng expert khớp văn bản đã chuẩn hóa trong log routed bước 14 trên 14 task đầu. So sánh này chỉ kiểm tra nhất quán đầu ra trên mẫu. Bank có trọng số đủ 15 task. Mã ghi index, hash prompt, ID và nhãn đã chuẩn hóa, không sao chép văn bản input.

Để tính lại, chuẩn bị Python 3.11, torch 2.16.0, transformers 4.57.3, tokenizers 0.22.2, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.8.0, safetensors 0.8.0, sentencepiece 0.2.3. Thiết bị đã dùng là MPS, có thể chọn CPU qua DEVICE. Đặt config.json, tokenizer.json, spiece.model, model.safetensors từ [Google T5-Large tại revision đã dùng](https://huggingface.co/google-t5/t5-large/tree/150ebc2c4b72291e770f58e6057481c8d2ed331a) trong thư mục t5 của GAP_TMP. SHA-256 được kiểm tra trong design.py và encode.py. SIG_ARCHIVE mặc định là ~/Desktop/sepia, cần embeddings_t5/t5-large/Long_Sequence và logs_and_outputs/sigroute_t5l_long_order4_gainlora_s7/outputs. Các bước dưới ghi lại CSV. Chạy trong bản sao nếu muốn bảo toàn phép đo cũ. Đặt GAP_TMP trước khi chạy.

```bash
set -e
export GAP_TMP="${GAP_TMP:?Set GAP_TMP to the parent of t5/}"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for script in design cv encode fit embedding decode report history changes selection support
do
  python3 "output/gap_audit/$script.py"
done
python3 output/gap_audit/audit.py --write
python3 output/gap_audit/stability.py --write
```

changes.py dùng lại extra.csv nếu đã có. Khi đổi dữ liệu nguồn, model hoặc thiết kế mẫu, chạy trong bản sao mới chưa có extra.csv. Hai bảng tổng hợp dùng --write để ghi lại, bỏ cờ để kiểm tra.

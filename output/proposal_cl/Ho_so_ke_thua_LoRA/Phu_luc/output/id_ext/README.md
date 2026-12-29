# Khi nào mean pooling không đủ để nhận diện task?

[Bảng tương tác](compare.html) · [Thiết kế ban đầu](protocol.md) · [Kiểm tra thêm đối thủ](stream_protocol.md) · [Thử lại trên WNUT](replication.md) · [Can thiệp pooling](extra.md)

**Kết luận.** Với 15 task SuperNI, ngay cả TF-IDF cũng nhận diện đúng nguồn trên toàn bộ mẫu gốc. Với 77 và 150 ý định tự nhiên, hidden states ngữ cảnh giúp rõ rệt, song Mahalanobis một tâm vẫn mạnh. Trong hai bài kiểm tra có cùng văn bản và hai mục tiêu cạnh tranh, trích đặc trưng từ vùng instruction cải thiện rõ rệt. Bằng chứng hiện tại ủng hộ nghiên cứu *thông tin nào được giữ lại khi pooling* và *khi nào đối thủ mới làm mất truy cập*. Chưa chứng minh cần một router phức tạp hay đã giảm quên về đáp án.

## 1. Kiểm tra trên đầu vào gốc

T5-Large đóng băng. Tầng 0 là lookup chưa có ngữ cảnh, tầng 12 và 18 là đầu ra block, tầng 24 sau chuẩn hóa cuối. Lấy trung bình trên các token không đệm, kể cả EOS. Mỗi cột T5 trong bảng dùng cùng quy tắc một tâm mỗi ID và Mahalanobis với covariance gộp OAS. Điểm chính là % đúng ID, các lớp ở bảng này có cùng số mẫu test. Các bộ khác nhau về số ID và ngân sách.

| Dữ liệu | ID | Train / test mỗi ID | TF-IDF | Tầng 0 | Tầng 12 | Tầng 18 | Tầng 24 | SigRoute tầng 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [SuperNI](super_results.csv) | 15 | 32 / 16 | 100 | 100 | 100 | 100 | 100 | 87,08 |
| [BANKING77](bank_results.csv) | 77 | 24 / 16 | 73,70 | 78,90 | 84,25 | 87,01 | 87,82 | 31,90 |
| [CLINC150](clinc_results.csv) | 150 | 24 / 16 | 80,08 | 82,25 | 91,88 | 94,54 | 93,71 | 32,46 |

- [Super-NaturalInstructions](https://arxiv.org/abs/2204.07705) dùng đúng 15 task cục bộ, gồm cả sinh và trích xuất. Cắt ở 512 token, giữ phần thân giống hệt giữa hai view. 27/240 câu test phải cắt. Bỏ Definition chỉ khi test làm điểm tầng 24 giảm xuống 77,08%. Bỏ cả khi fit và test đạt 98,75%, lookup đạt 95,42%. Việc xóa làm mất cả yêu cầu thật ở một số task. Đây là phép đo nguồn.
- [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) cùng một miền ngân hàng. [CLINC150](https://github.com/clinc/oos-eval) chỉ dùng intent trong phạm vi. Không thêm instruction hay tên intent vào input. Mỗi ý định được coi như một ID để phân tích cạnh tranh, chưa có expert từng intent. Cặp nhầm nhiều trong mẫu gồm thanh toán thẻ so với ghi nợ trực tiếp không nhận ra, hoặc tên người dùng so với tên trợ lý.
- [Kiểm tra 16 mẫu/ID](few.csv) rút từ cùng pool 24, seed 7, 27, 47. Trung bình tầng 0/18/24 là 75,38/85,17/84,23 trên BANKING77 và 80,72/93,53/92,17 trên CLINC150. Lợi ích của contextualization lặp lại, thứ hạng tầng cuối không cố định.
- SigRoute dùng K=5, rank 8, seed 7 như pilot trước. Với 24 mẫu mỗi ID, năm cụm có ít mẫu. Điểm này mô tả cấu hình ít mẫu, chưa so ở ngân sách gốc hay tối ưu K. [SuperNI](super_sig.csv) · [BANKING77](bank_sig.csv) · [CLINC150](clinc_sig.csv). Thử thêm cosine, subspace tối đa hạng 8, ridge, không coi là tái lập các thuật toán công bố khác.

## 2. Bổ sung ID ảnh hưởng thế nào đến truy cập?

[Chuỗi tích lũy](streams.csv) · [Thêm một ý định gần hoặc ngẫu nhiên](challenge.csv)

Theo dõi cùng 16 câu mỗi ID thuộc khối đầu. SuperNI dùng hai thứ tự có sẵn, giữ năm task đầu, kết quả 100% từ đầu đến cuối. Hai bộ intent dùng ba hoán vị, giữ mười ID đầu. Trung bình độ chính xác trên khối cũ của Mahalanobis tầng 24 giảm 94,58 → 85,21 trên BANKING77 và 99,17 → 92,71 trên CLINC150. Kết quả gồm cả cạnh tranh mới và thay đổi covariance.

Để giữ số ứng viên bằng nhau, chọn từng nhóm xấp xỉ mười ID rồi thêm đúng một intent gần nhất theo cosine tâm train hoặc một intent ngẫu nhiên khác ngoài nhóm. Giữ metric cũ. Tầng 24 cho kết quả sau, số đã làm tròn độc lập.

| Tập | Trước | Sau, ngẫu nhiên | Sau, gần nhất |
|---|---:|---:|---:|
| BANKING77 | 96,48 | 96,46 | 94,13 |
| CLINC150 | 99,18 | 99,17 | 97,33 |

Đây là đối chứng theo từng ID, có dùng ID đích khi dựng cấu hình, không dùng lúc tính điểm. Chuyển tiếp bị lặp giữa các hoán vị. Không diễn giải số lượt như số task độc lập.

## 3. Giữ nội dung và túi token, đổi mục tiêu thật

- [MAMS-ACSA](https://github.com/siat-nlp/MAMS-for-ABSA) chọn hai khía cạnh có nhãn cảm xúc khác nhau, bỏ miscellaneous. Bảy ID. 600 thân train và 295 thân test đủ điều kiện. [Khung](frames.json) · [Kết quả](mams_results.csv).
- [WNUT-17](https://aclanthology.org/W17-4418/) dùng [nhãn BIO](https://github.com/leondz/emerging_entities_17) để chọn một loại thực thể có mặt, một loại vắng mặt. Sáu ID. 600 thân train, 300 thân test. [Khung](wnut_frames.json) · [Kết quả](wnut_results.csv).

Mỗi thân có hai truy vấn. Chỉ đổi vị trí hai tên trong mỗi cặp, kiểm tra cùng multiset token. Một tên chỉ mục tiêu và tên còn lại chỉ thứ cần bỏ qua. Hai đáp án thực khác nhau theo annotation. Đánh giá mỗi truy vấn độc lập trên đủ bảy hoặc sáu lựa chọn. Điểm 50% ở lookup không phải xác suất đoán đều trên toàn bộ ID. Một bộ đọc chỉ nhìn túi token không thể giải đúng cả cặp. Cột two_way trong CSV là phép chẩn đoán có cấp hai ứng viên, không dùng làm điểm chính.

| Khung hai tên mới | MAMS ID | Đúng cặp | WNUT ID | Đúng cặp |
|---|---:|---:|---:|---:|
| TF-IDF riêng instruction | 46,78 | 16,95 | 39,83 | 18,67 |
| Lookup vùng instruction | 50,00 | 0 | 50,00 | 0 |
| SigRoute trên toàn câu | 45,59 | 8,47 | 30,83 | 0,33 |
| Mahalanobis toàn câu tầng 24 | 57,80 | 31,86 | 40,50 | 9,33 |
| MLP trên toàn câu, trung bình ba seed | 66,89 | 39,77 | 45,11 | 11,89 |
| T5 chỉ nhận instruction | 86,95 | 74,24 | 40,00 | 9,67 |
| Mahalanobis vùng instruction sau khi đọc toàn câu | 83,90 | 68,81 | 57,67 | 26,00 |

- Khi chỉ đổi vùng pooling từ toàn câu sang instruction, gain ID là +26,10 [21,53 đến 30,68] và +17,17 [13,00 đến 21,33]. Macro theo ID thay đổi từ 59,82 lên 80,77 và 39,13 lên 55,04. Khoảng 95% resample 10.000 lần theo thân trong từng khung, cố định bốn khung và mô hình. [MAMS](mams_intervals.csv) · [WNUT](wnut_intervals.csv).
- Tách instruction trước encoder lại tốt hơn về điểm ước lượng trên MAMS. Trên WNUT, đọc vùng instruction sau contextualization tốt hơn tách trước encoder 17,67 điểm. Không suy rộng một chiến lược chung. Tầng 12/18/24 vùng instruction lần lượt 46,78/61,02/83,90 và 46,00/45,67/57,67.
- Trên khung từng học với thân chưa gặp, vùng instruction đạt 100% cả hai bộ. Trên bốn khung mới, kết quả dao động 70,95–99,32 và 38,00–72,67. Khi thay tên bằng cách gọi gần nghĩa, còn 60,34 và 49,00. Kiểm tra một tên khi fit và test cho TF-IDF riêng instruction đạt 100% cả hai. Luật từ khóa vẫn mạnh khi chỉ có một tên. [MAMS theo khung](mams_frames.csv) · [WNUT theo khung](wnut_frames.csv).
- Cung cấp ranh giới là thông tin phụ. Từng khung có từ gợi ý về thứ tự, quy tắc viết tay biết khung và từ điển có thể giải bộ này. Bốn khung test mới chưa phải đánh giá instruction tự nhiên. Các truy vấn sinh ra để nghiên cứu, không phải benchmark ABSA hoặc NER nguyên bản. Chưa huấn luyện expert, chưa đo EM hay forgetting trên đáp án.

## 4. Hai can thiệp kiểm tra cơ chế

### Chỉ thay tỷ trọng token ở bước pooling

Lặp phần nội dung bốn lần không đổi yêu cầu. Giữ router đã fit. Lấy riêng trung bình các vị trí trong instruction và phần còn lại, rồi ghép trạng thái của một văn bản với tỷ trọng token của văn bản kia.

| Hidden states | Tỷ trọng khi pooling | [MAMS](mams_mix.csv) | [WNUT](wnut_mix.csv) |
|---|---|---:|---:|
| Gốc | Gốc | 57,80 | 40,50 |
| Gốc | Dài | 40,00 | 23,33 |
| Dài | Gốc | 43,05 | 37,67 |
| Dài | Dài | 27,12 | 26,67 |

Chỉ thay tỷ trọng đã làm mất 17,80 và 17,17 điểm. Hiệu ứng thay hidden states cũng có, mức độ khác nhau. Hai tác động có tương tác, không cộng trực tiếp. Đây là can thiệp trên truy vấn lặp và router cố định, không khẳng định quy luật độ dài tự nhiên.

### Thêm đúng một ID cạnh tranh

Mọi bộ ba ID ban đầu đều có mục tiêu thật và chưa có tên cần bỏ qua. Mỗi lần thêm ID mang tên bị loại hoặc trung bình các ID còn lại chưa xuất hiện. Cùng câu ở hai thời điểm. Giữ covariance cũ để loại ảnh hưởng cập nhật metric.

| Bộ và vùng đọc | Trước | Thêm ID không nhắc | Thêm ID được nhắc nhưng bị loại |
|---|---:|---:|---:|
| MAMS toàn câu | 85,39 | 80,62 | 70,02 |
| MAMS vùng instruction | 96,31 | 95,40 | 91,53 |
| WNUT toàn câu | 66,31 | 55,35 | 44,06 |
| WNUT vùng instruction | 86,67 | 84,13 | 71,81 |

[MAMS](mams_competition.csv) · [WNUT](wnut_competition.csv). Cập nhật cả covariance khi thêm ID bị loại cho điểm vùng instruction 82,47 và 59,00. Trích xuất cục bộ không giải quyết hết cạnh tranh. Thực nghiệm này dùng cấu hình theo từng truy vấn nên không thay thế một chuỗi online duy nhất. Nó không tách hết khác biệt tự nhiên về độ gần giữa các ID.

## 5. Tái lập và quyết định

Giữ Mahalanobis và phương án chỉ đọc instruction làm đối chứng. Ưu tiên kiểm tra xem có thể xác định đúng mục tiêu khi có nhiều ứng viên hợp lý, không cần cung cấp vị trí hoặc từ điển ở test. Bằng chứng tiếp theo cần đến từ yêu cầu tự nhiên độc lập, đo ảnh hưởng đến đáp án qua expert thực và đối chứng lexical mạnh. Nếu các luật đơn giản vẫn giải được, chưa có động lực cho module phức tạp.

Dùng [môi trường O4](../ag128/requirements.txt) trên Apple Silicon. Từ sepia chạy kiểm tra nhanh với Python chuẩn hoặc tái chạy toàn bộ với model T5 có sẵn.

```sh
bash output/id_ext/run.sh check
node output/id_ext/ui_check.js
bash output/id_ext/run.sh
```

Tệp gốc ngoài repo và feature ở `$AGWORK/id_ext`, mặc định trong ~/Library/Caches/sepia-ag128. [Nguồn](fetch.sh) · [SHA-256](sources.sha256) · [Trích feature](encode.py) · [Scoring](score.py) · [So sánh ngữ cảnh](diagnose.py) · [Cạnh tranh](competition.py). Tách train/test gốc, bỏ trùng chuẩn hóa, không dùng câu test để fit. Tầng cuối được đối chiếu với đường encoder hiện có. Khi mỗi ID chỉ có đúng một vector duy nhất trong điều kiện train một tên, covariance nội lớp bằng 0, dùng khoảng cách Euclidean cho lookup vùng instruction và T5 chỉ nhận instruction. Không ảnh hưởng thí nghiệm hai tên. SigRoute chấm trực tiếp copula, bỏ tính đồ thị không tham gia điểm, đối chiếu dự đoán trước và sau trên SuperNI. MLP 32 ReLU, ba seed, không tuning. Các kiểm tra bổ sung được ghi riêng, không phải xác nhận độc lập.

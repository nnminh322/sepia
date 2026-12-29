# Chỉ học đầu ra có thể thu hẹp bao nhiêu khoảng cách với LoRA mới?

[Bảng tương tác](compare.html) · [Điểm theo task](by_task.csv) · [Từng seed](by_seed.csv) · [Thiết kế](protocol.md) · [Tái lập và kiểm tra](reproduce.md)

**Trên 11 task mà expert cũ sau khi buộc chọn nhãn vẫn kém LoRA mới, lớp đầu ra thu hẹp 93,06% khoảng cách trung bình.** Khoảng cách giảm từ 15,82 xuống 1,10 điểm EM. Nếu mỗi task chỉ được tính phần cải thiện đến khi bắt kịp LoRA, tỷ lệ là **78,00%**. Yahoo vẫn kém 22,40 điểm. Trên Amazon, nguồn Yelp đã tốt hơn LoRA ngay từ đầu và việc học thêm đầu ra làm giảm 2,60 điểm.

## Bốn mức thích nghi

| Mức | Cách dự đoán | EM trung bình (%) |
|---|---|---:|
| 1 | Expert cũ đóng băng, sinh tự do | 20,53 |
| 2 | Cùng expert, chọn nhãn có tổng log xác suất cao nhất | 60,13 |
| 3 | Cùng expert, học hiệu chỉnh tuyến tính từ trạng thái cuối decoder | **71,90** |
| 4 | LoRA q/v mới học 128 câu, buộc chọn nhãn | **70,82** |

Mỗi task có trọng số bằng nhau. MNLI là task đầu O4, chưa có expert cũ nên chấm riêng. Dùng cùng bộ 128 câu và cùng tập chấm với [vòng O4 trước](../o4_direct/README.md). Chọn nguồn trong các expert đi trước bằng EM buộc chọn nhãn trên 32 câu đầu thuộc 128 câu. Giữ nguyên nguồn cho mức 1–3. Mức 1 vì thế khác con số 32,17% của lần chọn nguồn theo sinh tự do. LoRA mới dùng checkpoint cuối sau 32 bước học supervised Geometry B, không KD. Khi cho LoRA sinh tự do, điểm là 70,01%.

- Buộc chọn nhãn tăng 39,60 điểm, chưa cần học thêm trọng số. Học lớp đầu ra tăng tiếp 11,77 điểm, khoảng bootstrap 95% từ +9,64 đến +13,82.
- Mức 3 cao hơn mức 4 trung bình 1,08 điểm. Khoảng 95% của hiệu này từ −1,00 đến +3,12. Chưa đủ để kết luận mức 3 vượt trội hoặc tương đương LoRA trên mọi task. Chín trong 14 task đạt hoặc vượt LoRA theo trung bình, trong đó ba task đã vượt từ mức 2.
- Trên cả 14 task, khoảng cách trung bình giữa mức 2 và mức 4 chỉ còn 10,69 điểm do ba task đã vượt mốc. Tỷ số thu hẹp là 110,08% với khoảng 95% từ 91,54% đến 133,39%. Con số này cho phép phần vượt ở task này bù phần thiếu ở task khác. Tách 11 task còn khoảng cách dương cho kết quả 93,06%. Sáu trong 11 task này đạt hoặc vượt LoRA.
- Ở phép kiểm tra bổ sung giới hạn phần tăng tối đa bằng thiếu hụt ban đầu của từng task, 78,00% tổng số điểm thiếu được bù lại. Ba cách tính đều dùng hiệu chưa làm tròn. [Tổng hợp từng cách tính](draws/summary.csv).

## Theo từng task

Cột cuối là mức 3 trừ mức 4, tính bằng điểm phần trăm. Mức 2, 3, 4 cùng dùng danh sách nhãn đích. Mỗi task có một bộ học, ba seed và 56–192 câu chấm trong phép thử chính.

| Đích | Nguồn | 1 · Tự sinh | 2 · Chọn nhãn | 3 · Đầu ra | 4 · LoRA | 3 − 4 |
|---|---|---:|---:|---:|---:|---:|
| CB | MNLI | 82,14 | 82,14 | 87,50 | 91,07 | −3,57 |
| WiC | MNLI | 0,00 | 48,96 | 57,81 | 60,76 | −2,95 |
| COPA | WiC | 0,00 | 55,00 | 58,00 | 53,00 | +5,00 |
| QQP | COPA | 0,00 | 71,35 | 82,81 | 74,48 | +8,33 |
| BoolQ | COPA | 76,56 | 76,56 | 77,26 | 81,60 | −4,34 |
| RTE | MNLI | 64,58 | 77,60 | 77,60 | 82,64 | −5,03 |
| IMDb | WiC | 0,00 | 75,00 | 87,50 | 82,12 | +5,38 |
| Yelp | IMDb | 0,00 | 41,15 | 56,77 | 52,95 | +3,82 |
| Amazon | Yelp | 64,06 | 64,06 | 61,46 | 45,31 | +16,15 |
| SST-2 | Yelp | 0,00 | 89,58 | 95,14 | 90,97 | +4,17 |
| DBpedia | Amazon | 0,00 | 41,67 | 86,98 | 86,81 | +0,17 |
| AG News | IMDb | 0,00 | 43,75 | 77,43 | 73,09 | +4,34 |
| MultiRC | MNLI | 0,00 | 65,06 | 67,47 | 61,45 | +6,02 |
| Yahoo | Yelp | 0,00 | 9,90 | 32,81 | 55,21 | −22,40 |

Trên MNLI, dùng backbone làm điểm xuất phát, bốn mức lần lượt đạt 0,00%, 39,58%, 67,19% và 75,35%.

## Phần nào của đầu ra tạo ra khác biệt?

Từ một expert cố định, mỗi câu có hai loại đặc trưng. Thứ nhất là vector điểm log xác suất của K nhãn. Thứ hai là 1.024 giá trị cuối decoder tại bước đầu tiên, trước khi nhận bất kỳ token đáp án nào. Mức 3 chính dùng vector thứ hai để cộng một lượng điều chỉnh vào điểm của mỗi nhãn. Toàn bộ T5, LoRA cũ và lớp chiếu từ decoder ra từ vựng được đóng băng. Cả ba phương pháp bên dưới được chốt trước khi fit, áp dụng cùng một cách trên mọi task.

| Đầu ra học trên 128 câu | Expert cũ | Backbone trần | Số hệ số cho một task |
|---|---:|---:|---:|
| Chỉ hiệu chỉnh từ điểm K nhãn | 66,28 | 55,46 | 6–210 |
| Hiệu chỉnh từ decoder, phép chính | 71,90 | 62,46 | 2.050–14.350 |
| Đầu tuyến tính độc lập từ decoder | 72,47 | 63,67 | 2.050–14.350 |

Chỉ dùng điểm của K nhãn tăng 6,15 điểm so với mức 2. Đọc trực tiếp trạng thái decoder cho phép thu thêm thông tin. Đầu tuyến tính độc lập đạt điểm cao nhất trong lượt chính và chỉ cần một bước decoder, nhưng thứ hạng đổi ở seed nguồn 43. Không có bằng chứng nhất quán rằng phải cộng thêm điểm gốc của từng nhãn.

Với cùng lớp hiệu chỉnh chính, expert cũ hơn backbone **9,44 điểm**, khoảng 95% từ +7,19 đến +11,68, dẫn trên 10/14 task. Cách chọn expert đã dùng 32 câu học có nhãn và thử tất cả nguồn. Hiệu này đo lợi ích của cả việc chọn và tái sử dụng nguồn so với backbone. Nó chưa tách riêng tác động của từng dữ liệu lịch sử. Trên QQP, backbone có lớp đầu ra đạt 85,42% trong khi expert COPA có cùng lớp đạt 82,81%. Trên SST-2, hai số tương ứng là 65,45% và 95,14%.

Tổng số hệ số đầu ra bổ sung cho 14 task là 58.425 so với 33.030.144 khi lưu 14 LoRA mới. Đây là chi phí biên nếu các expert cũ và backbone đã tồn tại. Chưa cộng kho expert, việc thử nguồn và các lượt chấm K nhãn vào chi phí. Các kết quả không đo tốc độ hoặc mức tiết kiệm tổng bộ nhớ của cả hệ thống CL.

## Độ nhạy với checkpoint và cách chọn nguồn

| Nguồn | Mức 1 | Mức 2 | Mức 3 | Mức 4 |
|---|---:|---:|---:|---:|
| Chọn theo nhãn, nguồn O4 seed 7 | 20,53 | 60,13 | 71,90 | 70,82 |
| Cùng danh tính nguồn, checkpoint seed 43 | 18,32 | 56,21 | 73,59 | 70,82 |
| Chọn theo sinh tự do, nguồn seed 7 | 32,17 | 53,25 | 70,27 | 70,82 |
| Backbone không gắn LoRA cũ | 9,37 | 43,59 | 62,46 | 70,82 |

[Điểm chung và khoảng bootstrap](macro.csv) · [Từng seed](macro_seeds.csv). Ba cặp seed 7, 27, 47 cho điểm mức 3 lần lượt 71,69%, 71,95%, 72,06%, còn mức 4 lần lượt 70,78%, 70,21%, 71,46%. Ở mức 3, seed thay đổi cách chia ba fold phân tầng để chọn độ phạt L2. Fit lại trên cả 128 câu là bài toán lồi. Có 11/14 task chọn cùng độ phạt ở ba seed nên nghiệm trùng nhau. Ở mức 4, seed thay đổi khởi tạo, thứ tự batch và dropout. Ba lượt chính dùng chung một bộ học.

Bootstrap lấy lại câu ghép cặp và seed, giữ 14 task, bộ train và nguồn cố định. Các khoảng không điều chỉnh nhiều so sánh. Đầu ra được chọn độ phạt theo cross-validation, trong khi lịch LoRA cố định từ thí nghiệm trước. Có thể một cấu hình LoRA khác sẽ đổi kết quả so sánh. Tập test đã được dùng ở vòng đánh giá O4 trước.

## Khi thay đổi 96 trong 128 câu học

Để đo thêm độ nhạy theo dữ liệu, giữ 32 câu chọn nguồn của từng task, rút lại 96 câu hai lần từ phần train còn lại và huấn luyện 30 cặp mới gồm lớp đầu ra và LoRA. Tính riêng trên hai lần rút mới, rồi tính lại khi đưa seed 7 của bộ gốc vào. Tập chấm, checkpoint nguồn seed 7 và phương pháp chính không đổi. Phân tích này được thêm sau khi có kết quả đầu tiên. [Quy tắc lấy mẫu](draws.md) · [Điểm từng lượt](draws/per_run.csv) · [Từng task](draws/by_task.csv) · [Tổng hợp](draws/summary.csv).

| Bộ học | Mức 3 | Mức 4 | Thu hẹp trên task có L4 > L2 | Giới hạn phần bù từng task |
|---|---:|---:|---:|---:|
| 128 câu gốc, ba seed | 71,90 | 70,82 | 93,06% | 78,00% |
| Rút lại, seed 27 | 71,27 | 71,32 | 75,28% | 72,09% |
| Rút lại, seed 47 | 72,46 | 70,08 | 97,53% | 74,18% |
| Chỉ hai bộ mới | 71,86 | 70,70 | 84,46% | 76,12% |
| Bộ gốc seed 7 và hai bộ mới | 71,80 | 70,73 | 95,89% | 77,72% |

Số task có khoảng cách ban đầu dương thay đổi theo mỗi hàng. Chọn nhóm sau khi lấy trung bình các seed trong hàng, nên tỷ lệ của hàng gộp không phải trung bình hai tỷ lệ. Không dùng tỷ lệ từng task để tổng hợp vì mẫu số có thể gần 0. Các bộ có giao nhau. Số câu trùng với bộ gốc tính cả 32 câu cố định thường là 32–41, cao hơn ở CB (93) và COPA (56 hoặc 58). Với hai bộ mới, chỉ 7/14 task đạt hoặc vượt trung bình LoRA. Nên đọc cả điểm trung bình lẫn sai khác từng task.

## Kết luận cho thiết kế method

Mức 3 cạnh tranh với LoRA mới trong ngân sách 128 câu ở O4, kể cả khi thay bộ học và checkpoint nguồn. Phần lớn hiệu quả có thể đạt được bằng đầu tuyến tính độc lập từ decoder. Đây là đối chứng đơn giản quan trọng nếu đề xuất một cơ chế thích nghi phức tạp hơn.

Ba trường hợp đáng phân biệt khi thiết kế phép thử tiếp theo là Amazon, SST-2 và Yahoo. Trên Amazon, dùng trực tiếp Yelp đã tốt và học đầu ra còn làm giảm điểm ở cả ba bộ. Trên SST-2, cùng expert Yelp không sinh đúng định dạng nhưng có thể vượt LoRA khi học đầu ra ở cả ba bộ. Trên Yahoo, mức 3 vẫn kém LoRA 22,40 điểm ở phép chính và 19,27 điểm khi lấy trung bình ba bộ. Đây là dấu hiệu về giới hạn của cách đọc đầu ra đã thử. Chưa thể khẳng định task nào bắt buộc phải thêm LoRA. Cần đánh giá quyết định đó trên các task chưa dùng để xây dựng quy tắc.

Thí nghiệm đo từng task khi đã biết task đích và tập nhãn. Mỗi lượt dùng prefix cũ do SigRoute đã huấn luyện, không thay đổi các expert trong prefix. Điểm số chưa đo khả năng chọn task lúc suy luận, forgetting hay kích thước một hệ thống CL thực sự khi dùng đầu ra mới thay cho LoRA trong cả chuỗi.

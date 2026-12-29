# Một LoRA cho toàn bộ O4 có đủ không?

[Bảng tương tác](compare.html) · [Theo task](by_task.csv) · [Theo seed](by_seed.csv) · [Đối chiếu ghép cặp](contrasts.csv) · [Cách chạy](reproduce.md) · [Checkpoint](models/)

**Một LoRA MNLI học từ 128 mẫu giữ được điểm của các task cũ, nhưng hiệu năng trên task mới giảm rõ rệt so với khi có kho expert.** Trên 14 task sau, cùng head của [thí nghiệm trước](../o4_readout/README.md) đạt 64,54% EM, thấp hơn kho cũ 7,35 điểm và LoRA riêng 6,28 điểm. Mức giảm xuất hiện ở cả ba seed. Phiên bản đơn giản chỉ đọc trạng thái decoder đạt 66,47%. Phần lớn mức thiếu hụt trung bình của phiên bản này so với LoRA riêng đến từ DBpedia và Yahoo.

## Thí nghiệm đã chạy

Từng seed 7, 27, 47 bắt đầu bằng đúng checkpoint MNLI của seed đó, học 128 mẫu, hai epoch, 32 bước, không KD. Mỗi khi nhận task mới, giữ nguyên T5-Large, LoRA MNLI và các head đã học. Chỉ fit một head riêng trên 128 mẫu của task mới, không tìm nguồn và không replay. Biết trước task ID và các nhãn hợp lệ. Dùng chung bộ train cho các seed. Chỉ số là EM trên tập nhãn, tính trung bình đều giữa task rồi giữa seed. Xem [thiết kế trước khi chạy](protocol.md).

Cách chính của lần trước cộng một hiệu chỉnh tuyến tính từ trạng thái decoder vào log xác suất của từng chuỗi nhãn. Head tuyến tính độc lập bỏ điểm gốc và chỉ cần một bước decoder. Một đối chứng nhỏ hơn chỉ học từ K điểm nhãn. Các phương án dùng cùng cách chọn độ phạt bằng NLL qua ba fold trong tập 128 và cùng nguồn MNLI của từng seed. Đánh giá riêng từng phương án trên toàn chuỗi, không chọn head theo điểm test của từng task.

| Phương án | 14 task sau (%) | Đủ 15 task (%) |
|---|---:|---:|
| MNLI 128, chỉ chọn nhãn | 48,23 | 50,03 |
| MNLI 128, chỉ hiệu chỉnh từ điểm nhãn | 56,46 | 57,72 |
| **MNLI 128, head chính** | 64,54 | 65,26 |
| **MNLI 128, tuyến tính độc lập** | 66,47 | 67,06 |
| Backbone và head chính | 62,46 | 63,31 |
| Backbone và tuyến tính độc lập | 63,67 | 64,45 |
| Kho cũ và head chính | 71,90 | 72,13 |
| Kho cũ và tuyến tính độc lập | 72,47 | 72,66 |
| LoRA riêng, 128 mẫu mỗi task | 70,82 | 71,12 |

Trên MNLI, mốc chung là 75,35%. Cột đủ 15 task dùng mốc này cho tất cả phương án. Với các đối chứng, cột này ghép điểm đã có từ vòng trước. Để đo thay đổi khi bỏ kho, so sánh cùng loại head trên 14 task sau MNLI. Mọi chênh lệch trong báo cáo được tính trước khi làm tròn.

| Seed · 14 task sau | Head chính | Tuyến tính | Kho và head chính | Kho và tuyến tính | LoRA riêng |
|---|---:|---:|---:|---:|---:|
| 7 | 65,94 | 67,17 | 71,69 | 72,63 | 70,78 |
| 27 | 64,05 | 65,94 | 71,95 | 72,12 | 70,21 |
| 47 | 63,64 | 66,29 | 72,06 | 72,67 | 71,46 |

## Tác dụng của head và của LoRA MNLI

| Chênh lệch trên 14 task sau | Điểm EM | Khoảng 95% | Thắng / hòa / thua |
|---|---:|---:|---:|
| Học head chính so với chỉ chọn nhãn | +16,31 | [+13,51 đến +19,12] | 13 / 0 / 1 |
| Có LoRA MNLI so với backbone, head chính | +2,09 | [−0,43 đến +4,64] | 9 / 0 / 5 |
| Có LoRA MNLI so với backbone, tuyến tính | +2,80 | [+0,79 đến +4,84] | 7 / 1 / 6 |
| Tuyến tính độc lập so với head chính | +1,93 | [+0,38 đến +3,48] | 8 / 1 / 5 |
| Bỏ kho cũ, head chính | −7,35 | [−9,64 đến −5,04] | 4 / 0 / 10 |
| Bỏ kho cũ, tuyến tính | −6,00 | [−7,89 đến −4,13] | 4 / 1 / 9 |
| Head chính so với LoRA riêng | −6,28 | [−8,58 đến −4,07] | 5 / 0 / 9 |
| Tuyến tính so với LoRA riêng | −4,35 | [−6,36 đến −2,40] | 7 / 0 / 7 |

Khoảng bootstrap ghép cặp dùng 20.000 lượt rút lại seed và câu chấm trong từng task. Giữ nguyên tập task, thứ tự, bộ 128 câu và các nguồn cũ. Có ba seed nguồn MNLI 128 và một seed nguồn trong kho lịch sử. Chưa điều chỉnh nhiều so sánh. Các khoảng chỉ mô tả độ bất định trong điều kiện đã đo. Điểm tham chiếu LoRA riêng dùng lịch học cố định còn head có chọn độ phạt qua cross-validation.

Lợi ích của học đầu ra và lợi ích của tái sử dụng MNLI cần được đọc riêng. Với head chính, phần tăng so với backbone trần chỉ là 2,09 điểm và khoảng 95% còn chứa 0. Head tuyến tính độc lập tăng 2,80 điểm so với chính nó trên backbone. Chỉ có một thứ tự O4 và một task khởi đầu. Chưa rõ hiệu ứng này có lặp lại khi đổi task đầu hay không.

### Nếu giữ đúng checkpoint MNLI của kho cũ

| Đầu ra | MNLI 128 | MNLI lịch sử | Kho lịch sử | Kho trừ MNLI lịch sử · khoảng 95% |
|---|---:|---:|---:|---:|
| Head chính | 64,54 | 62,65 | 71,90 | +9,25 [+7,41 đến +11,12] |
| Tuyến tính độc lập | 66,47 | 64,70 | 72,47 | +7,77 [+6,02 đến +9,53] |

**Với head chính, cả 10 task mà bộ chọn dùng nguồn khác MNLI đều tăng điểm so với việc buộc dùng MNLI lịch sử.** Bốn task giữ MNLI cho dự đoán trùng khớp. Mức tăng lớn nhất là Amazon khi chuyển sang Yelp (+30,03 điểm) và DBpedia khi chuyển sang Amazon (+26,39 điểm). Với head tuyến tính độc lập, tám task tăng, hai task giảm và bốn task giữ nguyên.

Việc thay MNLI 128 bằng MNLI lịch sử chưa khôi phục được điểm của kho. Với head chính, thay đổi là −1,89 điểm, khoảng 95% từ −4,05 đến +0,27. Dữ liệu cho thấy giá trị của khả năng chọn biểu diễn khác ở từng đích. Chưa biết cần bao nhiêu expert để đạt mức đó.

Đối chứng này được thêm sau khi bắt đầu chạy. Các điểm tham chiếu cũ và tập test O4 đã được xem ở những vòng trước. Khi so riêng MNLI lịch sử với cả kho, hai bên có cùng checkpoint MNLI seed 7, cùng cách fit. Kho có thêm lựa chọn expert khác bằng 32 câu trong 128 câu học. Chênh lệch đo lợi ích của việc có thêm nguồn theo cách chọn đó. Khi so MNLI lịch sử với MNLI 128, dữ liệu, lịch huấn luyện và số seed nguồn đều khác. Chưa đo một kho mà **mọi** LoRA chỉ học 128 mẫu. [Chi tiết đối chứng](sensitivity.md).

## Điểm mất ở đâu?

| Đích | Số câu | Head chính | Tuyến tính | Kho và head chính | Kho và tuyến tính | LoRA riêng | Tuyến tính trừ LoRA |
|---|---:|---:|---:|---:|---:|---:|---:|
| CB | 56 | 95,24 | 94,64 | 87,50 | 94,64 | 91,07 | +3,57 |
| WiC | 192 | 53,99 | 48,61 | 57,81 | 56,77 | 60,76 | −12,15 |
| COPA | 100 | 55,67 | 58,33 | 58,00 | 51,00 | 53,00 | +5,33 |
| QQP | 192 | 84,55 | 84,90 | 82,81 | 82,29 | 74,48 | +10,42 |
| BoolQ | 192 | 80,90 | 81,42 | 77,26 | 78,12 | 81,60 | −0,17 |
| RTE | 192 | 84,20 | 83,68 | 77,60 | 79,17 | 82,64 | +1,04 |
| IMDb | 192 | 76,74 | 83,68 | 87,50 | 89,58 | 82,12 | +1,56 |
| Yelp | 192 | 42,53 | 42,53 | 56,77 | 59,90 | 52,95 | −10,42 |
| Amazon | 192 | 38,72 | 48,61 | 61,46 | 58,85 | 45,31 | +3,30 |
| SST-2 | 192 | 88,89 | 89,93 | 95,14 | 95,83 | 90,97 | −1,04 |
| DBpedia | 192 | 53,65 | 61,81 | 86,98 | 85,42 | 86,81 | −25,00 |
| AG News | 192 | 61,28 | 69,27 | 77,43 | 77,26 | 73,09 | −3,82 |
| MultiRC | 83 | 64,66 | 62,65 | 67,47 | 63,05 | 61,45 | +1,20 |
| Yahoo | 192 | 22,57 | 20,49 | 32,81 | 42,71 | 55,21 | −34,72 |

**So với LoRA riêng**, head tuyến tính độc lập thắng 7 và thua 7 task. DBpedia hụt 25,00 điểm, Yahoo hụt 34,72 điểm. Hai task này đóng góp 59,72 trong tổng chênh lệch ròng 60,90 điểm cộng qua 14 task, khoảng 98%. Nếu tạm bỏ cả hai, 12 task còn lại kém trung bình 0,10 điểm. Mức này có sự bù trừ lớn, chẳng hạn QQP tăng 10,42 điểm và WiC giảm 12,15 điểm. Việc tách hai task được thực hiện sau khi xem kết quả. Điểm chính luôn tính đủ 14 task.

**So với kho cũ**, Amazon là ví dụ đáng chú ý. Khi chỉ còn nguồn MNLI, head tuyến tính độc lập đạt 48,61%, hơn LoRA riêng 3,30 điểm nhưng kém head tuyến tính trên Yelp 10,24 điểm. Với head chính, khoảng cách tới Yelp tăng lên 22,74 điểm. Vì vậy, kết luận có đủ để thay LoRA đích hay không có thể khác với kết luận có tận dụng được nguồn tốt trong kho hay không.

| Nhóm bổ sung | Head chính | Tuyến tính | Kho và tuyến tính | LoRA riêng | Tuyến tính trừ LoRA · khoảng 95% |
|---|---:|---:|---:|---:|---:|
| Hai nhãn (8 task) | 73,70 | 74,15 | 74,48 | 73,38 | +0,77 [−1,80 đến +3,38] |
| Từ ba nhãn (6 task) | 52,33 | 56,23 | 69,80 | 67,41 | −11,18 [−15,34 đến −7,22] |

Cách nhóm này được thêm sau khi thấy kết quả ban đầu. Số nhãn đi cùng số ví dụ mỗi lớp, loại task và vị trí trong O4. CB có ba nhãn vẫn đạt 94,64% với head tuyến tính. Không dùng số nhãn để quyết định mở LoRA trên các task này. Ở WiC seed 27, cross-validation chọn tắt cập nhật cho head tuyến tính, khiến các điểm đồng hạng và nhãn đầu tiên được chọn. Head chính có cập nhật ở cả 42 lượt.

## Độ quên và chi phí

Đã đánh giá 120 ô của ma trận tam giác cho mỗi seed. Ở mỗi bước, chấm các head đã học trên đặc trưng test đóng băng, tách khỏi quá trình fit. Sau Yahoo, nạp lại ba mô hình và chạy lại toàn bộ từ token test. **Không thay đổi dự đoán trên 7.629 lượt chấm** gồm 2.543 câu cho mỗi seed. BWT và độ quên trung bình đều bằng 0,00 điểm. EM trung bình qua 15 thời điểm đạt 72,48% với head chính và 72,97% với đầu tuyến tính. Chỉ số theo thời gian cho trọng số cao hơn cho các task xuất hiện sớm. [Ma trận](matrix.csv) · [Đối chiếu sau khi nạp lại](reload.csv) · [Độ quên](retention.csv).

Khi biết task ID, chọn đúng head cũ là đủ để khôi phục đúng hàm dự đoán cũ. Không có tham số chung nào thay đổi sau MNLI. Kết quả này chưa kiểm tra sai sót của router khi thiếu task ID. Các head sau cũng không thay đổi biểu diễn mà task tiếp theo nhận được. Vì thế đây là phép đo chuyển giao từ một nguồn cố định, chưa cho thấy tri thức tích lũy qua chuỗi.

Mỗi mô hình giữ 2.359.296 hệ số LoRA và 58.425 hệ số cho 14 head, tổng **2.417.721** so với **35.389.440** nếu lưu 15 LoRA. Giảm 93,17% tham số bổ sung ngoài backbone. Chi phí vẫn tăng theo tổng số nhãn và cần biết head tương ứng. Head chính phải chấm từng chuỗi nhãn. Tỷ lệ tham số không phải số đo độ trễ hay bộ nhớ thực tế.

## Hàm ý cho thí nghiệm tiếp theo

Một mốc đáng giữ là head tuyến tính độc lập trên một LoRA cố định. Câu hỏi còn mở là khi nào việc đổi biểu diễn đáng chi phí học thêm LoRA. Trên DBpedia và Yahoo, cả hai loại head đọc từ MNLI đều kém cùng loại head đọc từ backbone. Với head tuyến tính, bỏ qua LoRA MNLI giúp DBpedia tăng từ 61,81% lên 70,31% và Yahoo từ 20,49% lên 31,42%. Cả hai vẫn còn cách LoRA riêng lần lượt 16,49 và 23,78 điểm. Đây là hai trường hợp nên thử cho phép chọn giữa backbone, LoRA cũ và học LoRA mới.

Có thể kiểm tra quyết định này bằng dự đoán ngoài fold trên 128 câu học, tính cả chi phí fit và thử nguồn. Cần chốt quy tắc trước và đánh giá trên thứ tự hoặc tập task khác. Các task hiện tại đã được dùng để tìm ra vấn đề. Chỉ đánh giá trên chúng sẽ không kiểm tra được khả năng chọn đúng khi gặp task mới.

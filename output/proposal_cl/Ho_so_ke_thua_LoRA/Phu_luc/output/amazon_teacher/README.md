# Yelp có giúp student học Amazon từ 128 câu?

[Bảng tương tác](compare.html) · [Điểm từng lượt](runs.csv) · [So sánh ghép cặp](contrasts.csv) · [Đề cương](protocol.md) · [Tái lập](reproduce.md)

**Yelp có năng lực dùng trực tiếp trên Amazon. Phần năng lực chuyển được sang student qua KD còn ít và không ổn định.** Adapter Yelp đóng băng đạt 57,55% EM trên Amazon. Student học 128 câu Amazon kèm KD từ Yelp đạt trung bình 43,28%, hơn không KD 1,34 điểm. Đổi teacher từ backbone sang Yelp tăng 3,33 điểm, trong đó khoảng 2 điểm xuất phát từ việc nhánh backbone thấp hơn mốc không KD. Phép trừ này mô tả điểm trung bình. [Đối chứng hoán vị cùng nhãn](shuffle/contrasts.csv) đạt 43,63%, tức vẫn giữ mức tăng khi phá liên kết giữa review và logits của riêng nó.

## Phép thử chính

Năm bộ 128 câu Amazon được lấy rời nhau từ train, mỗi bộ chạy với ba seed student 7, 27, 47. Dùng chung 384 câu chấm mới, không giao với các bộ học hay các câu đã dùng ở hai vòng trước. Cả ba nhánh dùng loss giám sát Geometry của B trên toàn bộ 128 câu. Hai nhánh KD cùng nhận 64 câu ngẫu nhiên cố định trong hai epoch, cùng trọng số đều, cùng khởi tạo và lịch cập nhật. Không đưa độ tự tin Yelp vào hệ số của backbone. Chấm greedy ở bước 32 với đúng task ID.

| Nhánh student | EM (%) | EM buộc chọn nhãn (%) | NLL ↓ |
|---|---:|---:|---:|
| Không KD | 41,94 | 41,86 | 0,5671 |
| KD từ backbone | 39,95 | 39,62 | 0,5995 |
| KD từ Yelp | 43,28 | 43,25 | 0,5559 |

| Hiệu EM (điểm %) | Trung bình | Khoảng t 95% theo bộ học | Bootstrap 95% theo bộ, seed và câu chấm | Thắng / thua |
|---|---:|---:|---:|---:|
| Yelp − Backbone | +3,33 | [+0,14 đến +6,53] | [−2,67 đến +9,39] | 11 / 4 |
| Yelp − Không KD | +1,34 | [−1,82 đến +4,49] | [−4,03 đến +6,22] | 10 / 5 |
| Backbone − Không KD | −2,00 | [−6,40 đến +2,41] | [−7,85 đến +6,30] | 6 / 9 |

Các hiệu tính trước khi làm tròn. Cột thắng/thua đếm 15 cặp bộ × seed. Hiệu Yelp − backbone dương ở cả 5 bộ khi lấy trung bình 3 seed, nhưng đổi dấu theo seed. Khoảng t chỉ phản ánh thay bộ học khi cố định ba seed và tập chấm. Bootstrap 20.000 lần thay cả ba trục, giữ cặp, cho khoảng rộng hơn. Với ba seed và một checkpoint Yelp, cả hai ước lượng đều có giới hạn. Không coi các dự đoán lặp trên 384 câu là quan sát độc lập.

| Bộ học | Không KD | Backbone | Yelp | Yelp − Backbone | Yelp − Không KD |
|---|---:|---:|---:|---:|---:|
| D1 | 35,68 | 39,67 | 40,97 | +1,30 | +5,30 |
| D2 | 44,53 | 42,45 | 43,32 | +0,87 | −1,22 |
| D3 | 41,32 | 38,28 | 42,36 | +4,08 | +1,04 |
| D4 | 47,92 | 42,62 | 49,91 | +7,29 | +2,00 |
| D5 | 40,28 | 36,72 | 39,84 | +3,13 | −0,43 |

- Tách theo seed 7, 27, 47, Yelp − backbone lần lượt là −1,67, +8,44 và +3,23 điểm. Yelp − không KD là +3,02, +4,48 và −3,49 điểm. Bỏ seed 7, hai hiệu trung bình là +5,83 và +0,49 điểm. [Theo bộ và seed](blocks.csv).
- Trên 5.760 lượt dự đoán ghép cặp, chuyển từ backbone sang Yelp sửa đúng 814 lượt và làm sai thêm 622 lượt. So với không KD, Yelp sửa đúng 557 lượt và làm sai thêm 480 lượt. [Chi tiết từng cặp](pairs.csv).
- Có lượt lệch mạnh về một nhãn. Ở D1 seed 7, student không KD đoán neutral 367/384 lần trong khi có 78 nhãn neutral. Ở D5 seed 7, cả Yelp và không KD đều đoán neutral 344 lần. Giữ mọi lượt trong thống kê. [Phân bố dự đoán](distributions.csv).

## Tại sao backbone là đối chứng khó diễn giải?

Khi [chấm trực tiếp hai teacher](teacher_scores.csv) trên cùng 384 câu, T5-Large đóng băng sinh 0 nhãn hợp lệ trong giới hạn 12 token. Nếu buộc chọn giữa năm chuỗi nhãn, nó đúng 98/384 (25,52%) và không chọn hai nhãn very. Adapter Yelp đúng 221/384 (57,55%) theo cả hai cách. Mức 0% phản ánh cả khả năng làm theo định dạng prompt. Điểm 57,55% là khả năng dùng thẳng expert lịch sử khi đã biết cần dùng Yelp. Nó chưa giải quyết việc tự chọn expert.

Trọng số KL mỗi epoch đều là 1,068855338 sau khi chia batch, sai số dưới 0,00000006. Loss KD trung bình ở epoch 2 là 0,3541 với backbone và 0,0350 với Yelp. Cả 1.440 bước của 45 student chính đều chạm ngưỡng clip gradient. Cân bằng hệ số không đồng nghĩa với cân bằng lực cập nhật. T5-Large không gắn adapter vẫn có tri thức tiền huấn luyện và có thể kéo student về định dạng sai. Vì vậy không thể xem hiệu Yelp − backbone là ước lượng riêng của forward transfer hoặc xem KD từ backbone là regularization thuần túy. [Nhật ký huấn luyện](training.csv).

## Đối chiếu với thí nghiệm tỷ lệ KD trước đó

D0 giữ nguyên 128 câu cũ, hai tập chấm 192 câu và năm seed cũ. Tái sử dụng 10 checkpoint không KD và Yelp random 50%. Huấn luyện riêng 5 student backbone với mặt nạ và từng hệ số KD đúng như nhánh Yelp cũ, kể cả phần phụ thuộc độ tin cậy của Yelp. D0 chỉ kiểm tra thay logits ở cấu hình cũ, được báo riêng vì cả dữ liệu và cách gán trọng số khác với D1–D5.

| D0 | Không KD | Backbone | Yelp | Yelp − Backbone |
|---|---:|---:|---:|---:|
| 192 câu A–G | 44,79 | 45,83 | 46,56 | +0,73 |
| 192 câu bổ sung | 46,25 | 46,56 | 49,90 | +3,33 |
| Gộp 384 câu | 45,52 | 46,20 | 48,23 | +2,03 |

Khoảng t 95% theo năm seed của hiệu gộp là [−1,99 đến +6,05]. Bỏ seed 7 còn +0,91 điểm. Đối chiếu này không thay thế phép thử với trọng số đều.

## Đối chứng hoán vị cùng nhãn

Bổ sung sau khi thấy kết quả chính vì backbone không sinh được nhãn hợp lệ. Trên từng cặp bộ × seed, thay logits Yelp của mỗi câu bằng logits của một câu khác cùng nhãn trong 64 câu đã chọn. Toàn bộ 960 vị trí được đổi, không lặp donor trong mỗi cặp. Mỗi nhóm giữ nguyên tập phân phối teacher và cùng chuỗi token gold. Chỉ dùng một hoán vị cho mỗi cặp. [Kế hoạch bổ sung](placebo.md) · [Kết quả](shuffle/contrasts.csv).

| Student | EM (%) | EM buộc chọn nhãn (%) | NLL ↓ |
|---|---:|---:|---:|
| Yelp đúng câu | 43,28 | 43,25 | 0,5559 |
| Yelp hoán vị cùng nhãn | 43,63 | 43,39 | 0,5636 |

Yelp đúng câu trừ hoán vị là **−0,35 điểm EM**, thắng 9 và thua 6 cặp. Khoảng t theo bộ là [−5,05 đến +4,35], bootstrap ba trục [−5,50 đến +5,02]. Bỏ seed 7 thì hiệu đổi thành +1,43. Chưa thấy lợi ích ổn định của việc ghép đúng từng review. Khoảng còn rộng nên chưa kết luận hai cách tương đương. Hoán vị vẫn giữ kiến thức từ Yelp theo nhãn. Vẫn có thể có chuyển giao thông tin theo lớp.

## Chẩn đoán theo nhãn

Tách nhóm sau khi xem kết quả để kiểm tra nguồn tăng EM. Hai nhãn có từ *very* đồng thời là hai mức sentiment cực trị và có nhiều token hơn. Không thể tách hai yếu tố bằng bảng này. [Chi tiết nhóm và từng nhãn](label_groups.csv).

| Mô hình | EM trên 154 câu có nhãn very (%) | EM trên 230 câu còn lại (%) | Tỷ lệ dự đoán very trên cả tập (%) |
|---|---:|---:|---:|
| Yelp trực tiếp | 79,22 | 43,04 | 49,22 |
| Student không KD | 30,82 | 49,39 | 20,90 |
| Student KD backbone | 28,40 | 47,68 | 17,88 |
| Student KD Yelp | 40,22 | 45,33 | 30,02 |
| Student KD Yelp hoán vị | 38,40 | 47,13 | 27,36 |

So với không KD, Yelp đúng câu tăng 9,39 điểm ở hai nhãn cực trị và giảm 4,06 điểm ở ba nhãn kia. Quy ra 15 lần chấm, hai nhãn cực trị tăng ròng 217 lượt đúng, ba nhãn còn lại mất 140 lượt. Lợi ích gộp chỉ còn 77/5.760 lượt. Cùng xu hướng còn xuất hiện khi hoán vị. Điều này tương thích với việc student học thiên hướng trả lời theo lớp từ Yelp, nhưng chưa xác định được đó là tri thức sentiment, xu hướng về độ dài chuỗi nhãn hay regularization.

## Hàm ý cho bài báo

Bằng chứng mạnh nhất nằm ở khả năng dùng lại trực tiếp adapter đã học. Yelp và Amazon có cùng năm nhãn, nên vẫn cần kiểm tra các cặp khác trước khi khái quát hóa. Khi báo cáo, tách ba đại lượng gồm năng lực expert trước khi học Amazon, hiệu quả ròng của KD so với không KD, và phần lợi ích phụ thuộc đúng từng input. Không dùng chênh 3,33 điểm với backbone làm mức forward transfer thực, hoặc quy 1,18 điểm oracle của toàn bài cho KD từ một cặp task.

Nếu phát triển method tiếp, nên đặt mốc dùng trực tiếp expert cũ vào bảng chính của thí nghiệm chuyển giao. Câu hỏi là khi nào cần học thêm và làm sao bảo toàn những gì expert cũ đã làm tốt. Tỷ lệ nhận KD và cách chọn từng câu chưa có đủ bằng chứng để làm đóng góp trung tâm.

Đã kiểm tra tổng cộng 75 checkpoint student (65 mới, 10 dùng lại), 28.800 lượt dự đoán student và 768 lượt dự đoán teacher trực tiếp. [Mã, dữ liệu và hướng dẫn tái lập](reproduce.md).

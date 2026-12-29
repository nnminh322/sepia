# Expert O4 có thể thay một LoRA mới học 128 câu không?

[Bảng tương tác 105 cặp](compare.html) · [Kết quả theo task](summary.csv) · [Ma trận gốc](matrix.csv) · [Thiết kế đã khóa](protocol.md) · [Tái lập](reproduce.md)

**Trong O4, Yelp → Amazon là trường hợp duy nhất expert cũ vượt student 128 mẫu khi sinh tự do.** Yelp đạt 64,06% trên Amazon, hơn trung bình ba student 18,92 điểm. Cả 104 cặp còn lại đều không vượt mốc student của đích tương ứng. Dù biết trước điểm test để lấy nguồn tốt nhất cho mỗi đích, kết quả vẫn là 1/14 task.

Khả năng sử dụng lại một phần tri thức xuất hiện ở nhiều cặp khác. Điều đáng chú ý nhất là khoảng cách giữa việc tự sinh nhãn hợp lệ và việc gán xác suất cao hơn cho nhãn đúng khi được cung cấp danh sách nhãn.

## Phép đo chính

Mỗi task mới nhận một bộ 128 mẫu. Chọn một expert từ toàn bộ nguồn đi trước bằng EM trên 32 mẫu đầu của bộ này, phá hòa bằng NLL thấp hơn rồi thứ tự O4. Đây là lựa chọn có giám sát, tốn một lượt thử mỗi nguồn trên 32 câu. Không cập nhật expert nguồn. Student là trung bình ba LoRA mới, seed 7, 27, 47, cùng dữ liệu, cùng loss giám sát B, không KD. Chấm đúng prompt của task đích, sinh tối đa 12 token, biết sẵn task cần làm. Mỗi đích có tối đa 192 câu test. CB và COPA dùng hết 56 và 100 câu. MultiRC dùng một câu cho mỗi đoạn văn, tổng cộng 83 câu.

| Đích | n | Nguồn chọn từ train | EM cũ (%) | Student (%) | Hiệu (điểm %) | Khoảng 95% theo câu |
|---|---:|---|---:|---:|---:|---:|
| CB | 56 | MNLI | 82,14 | 91,07 | −8,93 | [−19,05 đến +0,60] |
| WiC | 192 | CB* | 0,00 | 60,76 | −60,76 | [−66,67 đến −54,69] |
| COPA | 100 | CB* | 0,00 | 52,67 | −52,67 | [−56,00 đến −49,33] |
| QQP | 192 | COPA* | 0,00 | 74,48 | −74,48 | [−80,03 đến −68,75] |
| BoolQ | 192 | COPA | 76,56 | 81,60 | −5,03 | [−10,59 đến +0,35] |
| RTE | 192 | MNLI | 64,58 | 82,64 | −18,06 | [−24,48 đến −11,63] |
| IMDb | 192 | COPA* | 0,00 | 82,12 | −82,12 | [−87,15 đến −76,91] |
| Yelp | 192 | MNLI | 20,83 | 52,43 | −31,60 | [−39,93 đến −22,92] |
| **Amazon** | **192** | **Yelp** | **64,06** | **45,14** | **+18,92** | **[+12,85 đến +25,00]** |
| SST-2 | 192 | IMDb | 83,85 | 91,15 | −7,29 | [−12,67 đến −2,08] |
| DBpedia | 192 | COPA* | 0,00 | 78,13 | −78,13 | [−83,33 đến −72,57] |
| AG News | 192 | COPA* | 0,00 | 73,09 | −73,09 | [−77,43 đến −68,58] |
| MultiRC | 83 | COPA | 54,22 | 61,45 | −7,23 | [−17,27 đến +2,81] |
| Yahoo | 192 | AG News | 4,17 | 53,47 | −49,31 | [−55,21 đến −43,40] |
| **Trung bình đều 14 task** | | | **32,17** | **70,01** | **−37,84** | |

Dấu * đánh dấu sáu đích mà tất cả expert cũ đều đạt 0 trên cả 32 câu chọn nguồn lẫn tập test. Nguồn ghi trong bảng được chọn bằng tiêu chí phá hòa. Ở tám đích còn lại, nguồn chọn bằng 32 câu đều trùng với nguồn tốt nhất trên test. Việc trùng oracle ở đây không chứng minh router chính xác trên dữ liệu khác.

MNLI đứng đầu O4 nên không có nguồn trước đó. Student MNLI đạt trung bình 75,52%. Tất cả hiệu được tính trước khi làm tròn. Khoảng bootstrap ghép cặp 20.000 lần giữ cố định các mô hình, bộ học và nguồn đã chọn. Đây là khoảng mô tả từng task, không điều chỉnh nhiều so sánh.

## Tập nhãn giải thích được bao nhiêu?

Phân nhóm đích theo mức giao lớn nhất với một tập nhãn nguồn trong prefix. Expert thực tế được chọn có thể đến từ nguồn khác. Các số sau là trung bình đều theo task, đơn vị %.

| Nguồn đã có trong prefix | Số đích | Cũ sinh tự do | Student sinh tự do | Cũ buộc chọn | Student buộc chọn |
|---|---:|---:|---:|---:|---:|
| Có ít nhất một bộ nhãn giống hệt | 5 | 72,17 | 74,08 | 75,48 | 74,08 |
| Chỉ giao một phần | 3 | 29,86 | 62,85 | 42,88 | 63,60 |
| Không có nhãn chung | 6 | 0,00 | 70,21 | 55,95 | 71,71 |

Trên **91/105 cặp**, nguồn chưa sinh được nhãn hợp lệ nào của đích. Có 92 cặp đạt 0% EM. Vì thế điểm sinh tự do thấp có thể phản ánh nhãn đầu ra không phù hợp. Ngược lại, trùng nhãn cũng chưa đủ. WiC và BoolQ cùng dùng True/False, nhưng WiC trên BoolQ đạt 59,90% trong khi backbone đã đạt 78,13%. Nguồn COPA được chọn cho BoolQ đạt 76,56%, vẫn thấp hơn backbone. Trên MultiRC, luôn chọn nhãn phổ biến nhất trong 128 câu đạt 62,65%, cao hơn cả nguồn cũ và trung bình ba student.

## Khi chỉ cho chọn giữa các nhãn của task đích

Với T5 đóng băng, tính tổng log xác suất của từng chuỗi nhãn hợp lệ, kể cả EOS. Chọn chuỗi có tổng lớn nhất. Phép đo này cần biết danh sách nhãn, có thể thiên về chuỗi ngắn, và không dùng nhãn đúng của câu test để chọn đáp án. Điểm của **cùng một nguồn** ở mỗi dòng dưới đây thay đổi khi chỉ thay cách đọc đầu ra.

| Nguồn → đích | Sinh tự do | Buộc chọn | Backbone buộc chọn | Student buộc chọn |
|---|---:|---:|---:|---:|
| Yelp → SST-2 | 0,00 | 89,58 | 50,52 | 90,97 |
| WiC → IMDb | 0,00 | 75,00 | 48,44 | 82,12 |
| MNLI → RTE | 64,58 | 77,60 | 61,46 | 82,64 |
| IMDb → Yelp | 0,00 | 41,15 | 20,83 | 52,95 |
| MNLI → MultiRC | 0,00 | 65,06 | 53,01 | 61,45 |
| Yelp → Amazon | 64,06 | 64,06 | 21,35 | 45,31 |

Yelp tự sinh cả 192 câu SST-2 bằng năm nhãn Yelp. Tính xác suất hai chuỗi Good và Bad cho cùng đầu vào đưa kết quả lên 172/192 câu đúng. Không có bước huấn luyện lại, đổi prompt hoặc ánh xạ thủ công positive thành Good. Đây là bằng chứng có tín hiệu phân loại trong phân phối đầu ra. Kết quả chưa chứng minh năng lực đó do riêng dữ liệu Yelp tạo ra.

- Giữ nguyên nguồn chọn theo sinh tự do và chỉ thay cách chấm, điểm trung bình tăng từ 32,17% lên 53,25%.
- Chọn lại nguồn bằng điểm buộc chọn trên đúng 32 câu học, đạt 60,13%, so với student 70,82%. Oracle buộc chọn đạt 60,94%. Tỷ lệ thắng là 3/14 task.
- Hai trường hợp thắng thêm cần thận trọng. Trên COPA, WiC đạt 55%, bằng backbone, hơn student 2,00 điểm với khoảng [−5,67 đến +10,00]. Trên MultiRC, MNLI hơn 3,61 điểm với khoảng [−8,43 đến +16,06]. Chỉ Amazon có khoảng 95% của hiệu so với student hoàn toàn dương ở cả hai phép đo.

[Theo nhóm](groups.csv) · [Dự đoán test](predictions/) · [Theo câu ghép cặp](paired.csv) · [Toàn bộ lượt chấm](scores.csv)

## Kết quả có phụ thuộc một checkpoint tốt hay một bộ học yếu?

Các kiểm tra dưới đây được bổ sung sau khi xem một phần kết quả chính. [Thiết kế bổ sung](sensitivity.md) · [Hai seed nguồn](source_seeds.csv) · [Năm bộ Amazon khác](amazon_draws.csv).

- Giữ nguyên nguồn chọn ở seed 7 cho từng đích rồi lấy adapter cùng vị trí O4 ở seed 43. Với sinh tự do, chỉ Amazon vẫn vượt student. Đây là kiểm tra trên 14 nguồn đã chọn theo đích. Không chạy lại toàn bộ 105 cặp ở seed 43.
- Trên cùng 192 câu Amazon, Yelp seed 7 đạt 64,06%, seed 43 đạt 62,50%. Ba student chính đạt 35,94%, 49,48% và 50,00%. Chấm lại 15 student không KD từ 5 bộ 128 câu khác, trung bình 39,90%, từ 19,79% đến 53,65%. Cả hai phiên bản Yelp đều vượt **từng student trong 18 student Amazon**. Ngay cả phiên bản Yelp thấp hơn vẫn hơn student tốt nhất 8,85 điểm.
- Yelp trên SST-2 cũng đạt 0% khi sinh tự do ở seed 43. Khi buộc chọn, điểm là 82,29% so với 89,58% ở seed 7. Tín hiệu xếp hạng nhãn lặp lại, độ gần student thay đổi theo seed. WiC trên IMDb giảm từ 75,00% xuống 54,69% khi buộc chọn, nên chưa thể khái quát hóa ví dụ này.
- Điểm 57,55% của vòng trước đo Yelp trên 384 câu tách từ Amazon train. Điểm 64,06% ở đây dùng 192 câu khác từ test. Không diễn giải hiệu giữa hai số như tiến bộ của mô hình.

## Hàm ý cho nghiên cứu

Có thể phân biệt hai câu hỏi. Một là liệu có thể bỏ hẳn bước học task đích. Trong cấu hình này, chỉ Yelp → Amazon đáp ứng một cách thuyết phục. Hai là liệu tri thức cũ có ích dù chưa đủ thay thế một expert mới. Yelp → SST-2 và MNLI → RTE là những ví dụ đáng kiểm tra thêm vì cùng checkpoint cho hai kết quả rất khác tùy cách đọc đầu ra.

Khi chỉ được chọn một nguồn cố định và sinh tự do, đổi từ chọn bằng 32 câu sang chọn theo đáp án test đem lại 0 điểm thêm trong mẫu này. Khi buộc chọn nhãn, mức tăng tương ứng là 0,82 điểm. Điều này giới hạn phần cải thiện có thể kỳ vọng từ việc chỉ thay quy tắc chọn một nguồn cho cả task. Nó không giới hạn phương pháp trộn expert, định tuyến từng câu hoặc cập nhật trọng số.

Một thí nghiệm tiếp theo có giá trị là cố định từng expert đã chọn và so ba mức thích nghi trên cùng dữ liệu. Dùng trực tiếp, chỉ học cách cho điểm các nhãn đích, rồi học LoRA đầy đủ. Luôn có backbone dùng đúng cách chấm và cùng ngân sách nhãn. Câu hỏi là có thể khôi phục bao nhiêu hiệu năng với phần cập nhật nhỏ trước khi phải thêm expert mới.

Giới hạn chính là số task và thứ tự O4 cố định. Expert cũ được học bằng ngân sách lớn hơn. Student học đúng 128 câu, hai epoch. Nhiều task chỉ có một bộ 128 câu và mỗi tập chấm có nhiều nhất 192 câu. Việc dùng 32 nhãn và thử mọi expert là một công cụ chẩn đoán, chưa phải giải pháp tiết kiệm chi phí. Không suy ra từ các số này rằng KD đã tạo ra forward transfer hay mức tăng oracle 1,18 điểm của toàn bài.

Đã kiểm tra 28.503 dự đoán test chính, 3.360 dự đoán chọn nguồn và 6.758 dự đoán bổ sung. Tất cả kết quả trên dùng 40 student mới và 5 checkpoint student dùng lại cho phép chính, thêm 15 checkpoint Amazon có sẵn cho kiểm tra độ nhạy.

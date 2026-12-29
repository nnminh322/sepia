# LoRA cũ truyền được gì cho task mới?

[Quy trình và mã tái lập](protocol.md) · [Diễn biến học](curve.csv) · [Chênh lệch ghép cặp](curve_contrasts.csv) · [Các kiểu khởi tạo](summary.csv) · [Hình học](spaces.csv) · [Can thiệp](token_summary.csv)

**Kết luận cho đề xuất.** Giữ backbone và từng expert cũ bất biến, dùng Mahalanobis làm nền. Ưu tiên kiểm tra khả năng **giảm số bước cần để đạt một mức EM khi sinh tự do**. Trên một đích O4, chuyển cả phép biến đổi nguồn giúp học nhanh rõ rệt. Khác biệt gần như biến mất ở cuối. Chưa có lý do để thay đổi kiến trúc suy luận hay kết luận các task cùng họ dùng chung một không gian A.

## 1. Bắt đầu từ hành vi có thể kiểm chứng

Trong một câu đánh giá, expert Yelp có thể giúp ưu tiên bằng chứng đánh giá, khuếch đại độ tương phản tích cực–tiêu cực, hoặc đưa mô hình vào chế độ sinh nhãn ngắn. Chỉ phần đầu và giữa có khả năng phụ thuộc nội dung. Cả ba đều có thể có ích. Riêng việc nhận ra từ “good” chưa đủ để giải câu “I expected it to be good, but it wasn't”. Cần quan sát hành vi trên chính đầu vào đích khi thay đổi expert.

Với tập nhãn đích hữu hạn, mỗi nhãn được tính như một chuỗi hoàn chỉnh gồm EOS. Nếu mô hình gán xác suất tổng cộng 1% cho mọi nhãn hợp lệ, nhưng trong 1% đó nhãn đúng chiếm tới 95%, sinh tự do vẫn có thể thất bại. Ta có đẳng thức chính xác

> Loss chuỗi đúng = âm log tổng xác suất các chuỗi hợp lệ + âm log xác suất nhãn đúng khi đã giới hạn trong tập hợp lệ.

Đây là NLL chuỗi chưa chia theo độ dài. Không áp đẳng thức trực tiếp lên EM. Với đáp án mở không có tập hữu hạn, có thể so cặp đáp án thật với đáp án khác cùng kiểu để chẩn đoán, nhưng không gọi đó là phân rã đầy đủ. Không cấp danh sách nhãn cho decoder khi báo EM chính.

Phần chọn nhãn còn hai mức. Xếp câu tích cực cao hơn câu tiêu cực chỉ cần một thứ tự tốt. Chọn đúng Good hoặc Bad trên từng câu còn phụ thuộc ngưỡng. Sinh đúng chuỗi tự do đòi hỏi cả hai nhãn cạnh tranh được với toàn bộ từ vựng.

## 2. Bằng chứng trực tiếp trên T5-Large, O4

Dùng cùng 128 mẫu mỗi task, rank 8 tại 144 phép chiếu q/v, seed 7/27/47. Tất cả nhánh đích học cả hai thừa số. Yelp đến trước SST-2 và dùng năm mức từ very negative đến very positive. SST-2 sinh Good hoặc Bad. MNLI làm đối chứng khác họ. Chỉ chọn trước nguồn cho phép thăm dò này, chưa có thuật toán chọn nguồn tự động.

| Khởi tạo cho SST-2 | EM bước 8 | Chọn nhãn bước 8 | Ngoài tập nhãn bước 8 | EM bước 32 |
|---|---:|---:|---:|---:|
| Độc lập | 24,31 | 71,53 | 71,18 | 91,15 |
| Toàn bộ MNLI | 21,88 | 85,24 | 76,56 | 88,89 |
| Toàn bộ Yelp | **94,10** | **93,92** | 0,00 | 91,32 |
| Chỉ encoder Yelp | 90,28 | 90,45 | 0,00 | 89,93 |
| Chỉ cross-attention Yelp | 84,72 | 85,07 | 0,35 | 92,01 |
| Chỉ decoder self-attention Yelp | 82,99 | 82,81 | 0,00 | 92,01 |

Ở bước 8, cả ba seed từ Yelp đều vượt học riêng. Sau 32 bước, chênh +0,17 điểm, khoảng bootstrap có điều kiện [−2,26, +2,60]. Đổi sang MNLI vẫn tăng khả năng chọn nhãn ở bước 8. So Yelp với MNLI trên phép buộc chọn chỉ còn +8,68 điểm, so với +22,40 khi lấy học riêng làm mốc. Do đó cần cả nguồn khác họ và nguồn mất liên kết giữa input với nhãn để kiểm tra phần đặc thù.

Bước 8 dùng 8 batch × 8 mẫu đã gặp trong epoch đầu. Đây là quan sát hậu nghiệm ở một mốc, không phải thí nghiệm độc lập với 64 mẫu hoặc bằng chứng tiết kiệm chính xác bốn lần chi phí. Chênh lệch rất lớn một phần do mốc nằm ngay giai đoạn mô hình chuyển từ sinh văn bản ngoài tập nhãn sang sinh đúng định dạng. Mọi nhánh dùng cùng lịch học của baseline. Chưa tối ưu lịch hoặc điểm dừng riêng cho từng nhánh. Không thể dùng mốc test tốt nhất làm quy tắc triển khai.

[Router](routes.csv) chỉ dùng input và 128 mẫu train mỗi nhóm. Cả 192 câu SST-2 đều được chuyển đúng ở các bước 11–15 nên điểm tự route và oracle trùng nhau trên đích này. Đây không phải đánh giá toàn chuỗi về forgetting. Không gán kết quả mới cho +1,18 AP của [paper cũ](../../sigroute/doc-va-doi-chieu.md).

## 3. Có thể tìm tri thức trong A hoặc B không?

A đọc một số tổ hợp đặc trưng của trạng thái vào. B biến các tọa độ đó thành thay đổi của Q hoặc V. Tại một module, cùng phép biến đổi có thể được viết dưới nhiều cơ sở khác nhau vì có thể đổi cơ sở ở giữa rồi đổi ngược. Một cột B hay hàng A riêng lẻ không có định danh ngữ nghĩa duy nhất. Đại lượng đáng kiểm tra là tác động thực của tích BA lên mẫu đích và thay đổi hành vi sau khi học.

| So sánh trên 45 checkpoint O4 | Không gian hàng A | Không gian cột B | Không gian hàng của phần A học thêm |
|---|---:|---:|---:|
| Khác task, cùng seed | 97,14% | 3,55% | 8,08% |
| Cùng task, khác seed | 1,01% | 12,51% | 22,99% |
| Khác task, khác seed | 0,83% | 3,46% | 8,04% |
| Khác task, cùng tập nhãn, khác seed | 0,83% | 7,41% | 13,92% |
| Khác task, nhãn rời nhau, khác seed | 0,83% | 3,08% | 7,39% |

Đây là chồng lấp hình học, không phải tỷ lệ tri thức dùng chung. Với hai không gian ngẫu nhiên đẳng hướng cùng hạng, kỳ vọng là 0,78%. B và phần thay đổi của A có tín hiệu lặp lại qua seed, nhưng nhóm nhãn trùng còn lẫn độ giống về bài toán. Cần đổi nhãn có kiểm soát mới tách được. Không kết luận A ở mọi LoRA đều vô dụng. Hiện tượng nhiễu do khởi tạo chung cũng đã được báo cáo trong học liên kết ở [FedSAIL](https://arxiv.org/abs/2609.32485). [Zhu và cộng sự](https://proceedings.mlr.press/v235/zhu24c.html) đã phân tích sự bất đối xứng giữa hai thừa số.

Khi sao chép A rồi đặt B bằng 0, hàm ban đầu y hệt backbone. Ta thay không gian của bước cập nhật đầu, không đem theo nguyên ánh xạ. Với B khác 0 và A bằng 0 thì đổi phía được ưu tiên khi học. Đây là lý do phải đo riêng hai phép thử.

| Phần mượn, phần còn lại khởi tạo bằng 0 | Yelp | Ngẫu nhiên cùng phổ | MNLI |
|---|---:|---:|---:|
| A, EM bước 32 | 89,41 | 90,80 | 90,80 |
| B đã khớp chuẩn, EM bước 32 | 90,63 | 90,28 | 85,94 |

Chưa có lợi thế rõ trước ngẫu nhiên hoặc học riêng. Đặc biệt, B của Yelp tốt hơn B của MNLI có thể phản ánh chuyển giao âm từ MNLI. Không suy ra B Yelp mang tri thức hữu ích chỉ từ hiệu đó. Hai nhánh này chưa được đo ở bước 8. [Đề xuất cũ](../Ke_thua_LoRA.md) lưu hướng từ gradient ban đầu, khác với A đã học đang được thử. Thiết kế đó vẫn cần đối chứng riêng.

## 4. Tri thức nằm ở đâu?

Trên T5, Q encoder có thể thay đổi tín hiệu được truy vấn trong câu. V encoder thay đổi nội dung được truyền theo trọng số chú ý. Q cross-attention được tạo từ trạng thái decoder và V cross-attention từ đầu ra encoder. Decoder self-attention xử lý ngữ cảnh đầu ra. Với duy nhất một vị trí đầu decoder, Q self-attention không thể thay đổi softmax trên một key. Vẫn có thể có tác động của V, hoặc của Q ở các bước tiếp theo. Cả FFN và embedding nền có thể tham gia tính toán dù không chứa LoRA.

**Ba mức kiểm chứng.**

1. Dùng QR/SVD và góc chính để xác định cấu trúc lặp lại qua seed. Không suy ra ý nghĩa từ độ giống.
2. Gắn hệ số vào mỗi cập nhật LoRA, đo đạo hàm của chênh logit giữa hai lớp sau khi cân bằng đầu vào. Ở điểm tắt mọi LoRA, tác động vi phân của Yelp là +0,412 từ encoder, −0,011 từ cross-attention, −0,011 từ decoder self-attention. Riêng Q encoder đóng góp +0,388. Đây là xấp xỉ cục bộ tại backbone theo tinh thần [attribution patching](https://aclanthology.org/2024.blackboxnlp-1.25/). Độ lớn còn phụ thuộc chuẩn của adapter. WiC có đạo hàm tổng lớn hơn Yelp, vì thế không dùng nó làm thuật toán chọn nguồn.
3. Bật và tắt các module thật trên test, không cập nhật SST-2. AUC xếp thứ tự bằng logit Good trừ Bad ở token đầu cho kết quả sau.

| Nguồn | Bật toàn bộ | Chỉ Q encoder tầng 1–8 | Bỏ Q encoder tầng 1–8 |
|---|---:|---:|---:|
| Yelp | 96,60 | 77,06 | 96,26 |
| MNLI | 87,71 | 90,34 | 88,08 |
| WiC | 92,20 | 88,73 | 91,03 |

Backbone đạt 55,66. Trong tất cả cấu hình trên, kể cả backbone, token greedy đầu tiên chưa bao giờ là Good hoặc Bad. Với Yelp, xếp hạng đạt 96,60% AUC, nhưng Good/Bad chỉ thắng đúng trên 72,92% câu nếu yêu cầu logit đúng cao hơn hẳn logit còn lại. Có 1,39% hòa. Đây là ba thước đo khác nhau.

Một vị trí nhạy với gradient có thể không cần thiết khi cả mạng hoạt động. Và một nguồn khác họ cũng có thể giúp truy cập tín hiệu cảm xúc đã tồn tại trong backbone. Chưa đủ bằng chứng cho tuyên bố Yelp đã học ra khái niệm cảm xúc mà T5 trước đó thiếu. Muốn kiểm tra kỹ hơn, giữ nguyên backbone rồi thay activation tại đầu ra attention giữa đường tắt và bật LoRA trên cùng câu. Làm cả hai chiều, đo hiệu trên logit lẫn hiệu sau một ngân sách học cố định. Chỉ tiếp tục nếu kết quả có thể thay đổi quyết định mượn khối nào.

## 5. Hệ quả cho method

**Ưu tiên khởi tạo và quá trình học, giữ kiến trúc phục vụ hiện tại.** Sao chép tham số sang nhánh mới tách biệt, reset optimizer, học rank 8. Không buộc expert cũ chạy khi suy luận. Chi phí lưu vẫn tăng theo số task. Nếu lịch sử chỉ giúp khởi động nhanh, tối ưu để tận dụng đường học đó quan trọng hơn xây bộ trộn ở inference.

**Giả thuyết có thể kiểm chứng.** Một phần khả năng phân biệt mẫu có thể đã xuất hiện trước khi task mới biết sinh đúng chuỗi. Khi có ít dữ liệu, nên kiểm tra xem chỉ học cách đưa xác suất về tập chuỗi hợp lệ có đủ để khai thác khả năng này hay không. Phép thử sạch là khóa LoRA nguồn, sao chép nó sang student, công bố tập chuỗi xuất hiện trong train đích, rồi bỏ ghép cặp input–nhãn đích ở pha đầu. Tối ưu âm log tổng xác suất các chuỗi hợp lệ trên từng input đích. Sau đó chuyển về CE bình thường. So với CE từ đầu, cùng bước, cùng số input, báo thêm chi phí tính mọi chuỗi. Bản chỉ học tính hợp lệ có thể sụp về một nhãn và cũng có thể làm hỏng thứ tự. Đó là kết quả có giá trị bác bỏ giả thuyết. Không tự đặt thêm loss để che hiện tượng này.

**Đối chứng quan trọng hơn thiết kế cầu kỳ.** Huấn luyện lại một Yelp với nhãn train nguồn bị hoán vị trước khi xóa dữ liệu. Giữ nguyên phân phối nhãn, văn bản, khởi tạo và bước học. So với Yelp thật, MNLI, WiC, nguồn ngẫu nhiên cùng phổ của cả tích BA và baseline độc lập có lịch học mạnh. Thử các cặp có cùng họ khác nhãn, khác họ cùng nhãn và hoán đổi cách đặt tên nhãn đích. Đo cả các mốc đầu lẫn cuối và diện tích dưới đường học tại ngân sách cố định. Nếu Yelp hoán vị cho cùng lợi ích, thu hẹp claim về thích nghi chung. Nếu Yelp thật thắng khi buộc chọn nhãn và khi sinh tự do trên nhiều support mới, mới xét cách chọn và chuyển phần hữu ích.

**Khoảng trống còn phải chứng minh.** [MoCL](https://aclanthology.org/2024.naacl-short.39/) và [SAPT](https://aclanthology.org/2024.acl-long.625/) đã kết hợp module. [LoDA](https://proceedings.mlr.press/v306/he26f.html) và [READ](https://arxiv.org/abs/2609.31600) đã khai thác không gian chung hoặc kết nối một chiều. [LoRA-One](https://proceedings.mlr.press/v267/zhang25ax.html) và [SLICE](https://arxiv.org/abs/2605.12752) đã dùng gradient để khởi tạo, SLICE có buffer. [Form Over Content](https://arxiv.org/abs/2609.19589) cảnh báo ảnh hưởng của định dạng lên gradient similarity. [Do Models Really Learn to Follow Instructions?](https://arxiv.org/abs/2305.11383) có tiền lệ phân tích hiệu ứng học định dạng. Chưa thể nhận novelty từ warm start, khối Q, phân rã xác suất hay việc thấy học nhanh. Câu hỏi hẹp đáng theo đuổi là liệu có thể dự đoán và bảo toàn phần lợi ích từ giám sát nguồn khi đổi quy ước sinh đáp án, không replay và không tăng chi phí suy luận. Pilot chưa giải quyết chọn nguồn online và chưa chứng minh khái quát.

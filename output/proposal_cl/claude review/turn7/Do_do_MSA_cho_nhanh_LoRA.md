# Dùng MSA đo độ tương đồng giữa các nhánh LoRA

29 thg 12, 2026 · @Nguyễn Nhật Minh

**Ý tưởng so các nhánh LoRA có động lực hợp lý, nhưng MSA không phù hợp để làm việc đó ở đây.** Tôi đã tính MSA trên 30 LoRA thật của 15 task. Nó không nhận ra nổi hai LoRA của cùng một task, và không dự báo expert cũ nào dùng được cho task mới.

**Giả thuyết đa tạp ủng hộ việc mô tả mạng bằng geometry. Nó không ủng hộ bước suy ra “geometry giống nhau thì tri thức chuyển giao được”.** Bước này cần thêm nhãn của task mới.

## Động lực đúng đến đâu

| Mệnh đề | Đánh giá |
| --- | --- |
| Dữ liệu nằm gần một đa tạp ít chiều | Giả thuyết được dùng rộng rãi, hợp lý |
| Mạng học bằng cách bẻ cong đa tạp đó | Hợp lý, và là lý do paper đề xuất MSA |
| Hai mạng bẻ cong giống nhau thì tính giống nhau | Paper ủng hộ trên mạng nhỏ, RNN và diffusion |
| Hai mạng bẻ cong giống nhau thì giúp được cùng một task | Không suy ra được. Paper không bàn về chuyển giao |

MSA đo metric nội tại, tức độ dài và góc ngay trên đa tạp. Nó cố ý bỏ qua cách đa tạp được đặt trong không gian ẩn. Đầu ra tuyến tính của mình lại phụ thuộc đúng vào cách đặt đó. Hai ví dụ nhỏ cho thấy độ lệch này:

| So hai biểu diễn | Độ giống theo MSA | Độ đúng của đầu ra tuyến tính |
| --- | --: | --- |
| Dải phẳng và dải cuộn tròn | 1,00 | 54,7% so với 98,9% |
| Dải phẳng và dải bị kéo giãn | 0,17 | 99,1% so với 99,1% |

MSA có thể báo giống hệt khi khả năng dùng khác hẳn, và báo khác nhiều khi khả năng dùng như nhau.

## Kết quả trên LoRA thật

Tôi làm theo cách paper áp dụng cho text embedding: lấy bốn câu, nội suy thành một mặt hai chiều, rồi tính đạo hàm chính xác qua encoder T5-Large có gắn LoRA. Có 30 mặt từ 15 task. LoRA seed 27 được so với LoRA seed 47.

| Độ đo | Cùng task | Khác họ task | Nhận đúng task, trên 30 lần | Tương quan hạng với mức dùng được của expert cũ |
| --- | --: | --: | --: | --: |
| MSA | 0,471 | 0,472 | 3 | −0,13 (−0,35 đến 0,08) |
| CKA trên biểu diễn | 0,878 | 0,832 | 9 | −0,09 (−0,31 đến 0,11) |
| CKA trên phần thay đổi so với T5 gốc | 0,650 | 0,537 | 10 | −0,14 (−0,41 đến 0,12) |
| Cosine trọng số LoRA | 0,014 | 0,001 | 28 | +0,28 (0,01 đến 0,53) |
| Độ đúng của expert cũ trên 32 câu có nhãn |  |  |  | +0,65 (0,38 đến 0,84) |

Đoán ngẫu nhiên nhận đúng task 2 trên 30 lần, nên MSA gần như ngang đoán ngẫu nhiên. Đây không phải do quá ít điểm đo: chênh lệch giữa cùng task và khác task là −0,0007, khoảng −0,012 đến 0,011.

Cột cuối xét 12 task đích có ít nhất ba expert cũ. Khi chọn một expert theo từng độ đo rồi dùng thẳng, độ đúng trung bình là:

| Cách chọn expert | Độ đúng (%) |
| --- | --: |
| Ngẫu nhiên | 43,14 |
| MSA | 43,42 |
| CKA trên phần thay đổi | 46,46 |
| Cosine trọng số | 53,06 |
| Thử trên 32 câu có nhãn | 59,31 |
| Biết trước expert tốt nhất | 59,78 |

## Vì sao MSA thất bại ở đây

- **Mặt nội suy giữa các câu không phải là câu thật.** Văn bản rời rạc, nên phần lớn điểm trên mặt này nằm ngoài vùng LoRA được học. Mạng cũng biến đổi rất gấp giữa các câu. Đây là cách giải thích của tôi, chưa được kiểm chứng riêng.
- **MSA không nhìn vào nhãn.** Hai task có thể đọc cùng một câu theo hai cách khác nhau.
- **Muốn so thì phải có LoRA của task mới.** Khi task mới vừa đến, LoRA đó chưa tồn tại. Phải học thử trước rồi mới đo được, trong khi thử thẳng expert cũ trên 32 câu rẻ hơn và tốt hơn.

## Tôi cần sửa một nhận định cũ

Trong bản phản biện sáu paradigm, tôi viết rằng khoảng cách trọng số gần như không mang thông tin về quan hệ task. **Nhận định đó sai.** Cosine trọng số rất nhỏ về trị số, nhưng thứ hạng của nó nhận đúng task 28 trên 30 lần và phân biệt được cùng họ với khác họ (AUC 0,84). Điều này cũng làm cách làm của [TORA](https://arxiv.org/html/2610.01702v1) đáng tin hơn tôi từng viết.

Kết luận còn lại của bản đó vẫn giữ: công thức hạng thấp không dùng được để biện minh cho phần dư, vì phép trừ trọng số vẫn không làm bài toán dễ hơn.

## Nên dùng độ đo nào

1. **Để chọn expert cũ:** thử trực tiếp trên một ít câu có nhãn. Đây là mốc mọi độ đo geometry phải vượt qua.
2. **Để lọc nhanh khi kho expert lớn:** cosine trọng số là ứng viên, nhưng cần học thử LoRA mới vài bước và TORA đã đi hướng này.
3. **Để phân tích trong bài:** dùng độ khớp giữa geometry và nhãn. Ở lượt trước nó tương quan +0,64 với lợi ích của expert cũ.
4. **MSA:** không đưa vào bài.

Ý tưởng dùng độ giống biểu diễn để dự báo chuyển giao cũng đã có từ [Dwivedi và Roig, 2019](https://arxiv.org/pdf/1904.11740). Họ báo tương quan trung bình 0,70 trên 17 task ảnh, nên hướng này có động lực nhưng không còn mới.

## Giới hạn của phép thử

- Chỉ đo encoder, chưa đo decoder.
- LoRA dùng để đo học 128 mẫu. Mức dùng được của expert cũ lấy từ các checkpoint trước đó trong repo, có ngân sách khác.
- Mức dùng được là khi gọi thẳng expert với tập nhãn cho trước, chưa học lại đầu ra.
- Chỉ thử một cách dựng đa tạp, theo paper.

Mã và kết quả ở `claude review/turn7`. Paper gốc: [2603.28764](https://arxiv.org/pdf/2603.28764).

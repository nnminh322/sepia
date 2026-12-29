# Phản biện phân tích sáu paradigm

Bản sửa được: https://claude.ai/artifact/Nro9TTWNUFqSt9BkDvfj17

29/12/2026

## Kết luận

**Kết luận của bài gần trùng với kết luận của tôi ở lượt trước.** Cả hai đều giữ expert cũ bất biến, thử dùng lại trước, chỉ học phần còn thiếu khi cần, cho phép quay về học độc lập, và không cộng dồn mọi LoRA. Đổi câu hỏi từ "khởi tạo LoRA mới thế nào" sang "có cần LoRA mới không" là một bước tiến đúng.

**Phần chứng minh thì chưa đứng vững ở ba chỗ:**

1. Bảng làm bằng chứng chính so hai cách đọc đầu ra khác nhau, nên phóng đại lợi ích của việc dùng lại expert.
2. Điều kiện toán học cho phần dư, khi tính trên LoRA thật của repo, không chấp nhận cặp nào, kể cả hai LoRA của cùng một task.
3. Số liệu O4 chưa cho thấy rõ task nào vừa có nguồn cũ hữu ích vừa cần học thêm biểu diễn. Đó lại là vùng duy nhất mà phần dư có giá trị.

Vì vậy tôi đồng ý với kiến trúc như một khung làm việc, nhưng chưa đồng ý gọi nó là paradigm đã được lý thuyết và thực nghiệm ủng hộ.

## Hai kết luận trùng và khác ở đâu

| Điểm | Phân tích này | Kết luận trước của tôi | Nhận xét |
|---|---|---|---|
| Expert cũ | Bất biến | Bất biến | Trùng |
| Thứ tự quyết định | Dùng lại, thêm phần dư, học độc lập | Đo phần còn thiếu rồi chọn dùng lại, chỉ sửa đầu ra, xếp chồng hoặc độc lập | Trùng |
| Cộng dồn mọi LoRA | Không ưu tiên | Không | Trùng |
| Khởi tạo từ LoRA cũ | Đối chứng | Đối chứng | Trùng |
| Hệ số của nguồn khi xếp chồng | Cố định bằng 1, hoặc không dùng nguồn | Học hệ số α | Khác. Cố định bằng 1 rủi ro hơn khi nguồn lệch |
| Mức ủng hộ của lý thuyết | Mạnh cho đọc lại, tốt cho phần dư | Có điều kiện: task gần và lượng dữ liệu trung bình | Khác |
| Giá trị cho task tương lai | Câu hỏi dài hạn rất tiềm năng | Chưa bàn | Nên để ngoài bài này |
| Đối thủ T5 gốc kèm đầu ra | Có trong danh sách | Tôi đã bỏ sót | Phân tích này đúng hơn |

## Chỗ hổng 1: bảng bằng chứng chính so chưa công bằng

Trong bảng 128 mẫu, LoRA độc lập trả lời bằng cách chấm điểm các chuỗi nhãn có sẵn của T5. Nguồn đóng băng lại được học thêm một lớp đầu ra riêng. Hai bên khác nhau cả về biểu diễn lẫn cách đọc.

Repo đã có số đo tách hai yếu tố này cho Yelp, trong `acquisition/own.csv` và `decoder.csv`, trung bình ba seed:

| Phương án trên Yelp, 128 mẫu | Accuracy |
|---|---:|
| LoRA Yelp mới, đọc bằng chuỗi nhãn | 52,95 |
| LoRA Yelp mới, học thêm lớp đầu ra | 58,51 |
| LoRA IMDb đóng băng, học thêm lớp đầu ra | 59,03 |

Khi cho cùng cách đọc, khoảng cách từ khoảng 6 điểm còn 0,5 điểm, và khoảng tin cậy là −7,64 đến 6,77. Con số 60,29 so với 43,88 trong bài đến từ một bộ dữ liệu học khác, nhưng có cùng sự bất đối xứng này. Lớp đầu ra của LoRA Yelp dùng lại chính 128 nhãn đã huấn luyện LoRA, nên phép đo này cũng chưa hoàn hảo.

**Đọc đúng:** với Yelp, dùng lại IMDb cạnh tranh được với LoRA mới và rẻ hơn. Chưa có bằng chứng nó tốt hơn 16 điểm.

### Thiếu đối thủ là T5 gốc

Bảng cũng không có cột T5 gốc kèm lớp đầu ra. Kết quả trên 14 task O4 sau MNLI, 128 mẫu:

| Phạm vi | T5 gốc + đầu ra | Thêm quyền dùng nguồn cũ | LoRA mới, đọc chuỗi nhãn |
|---|---:|---:|---:|
| 14 task | 71,00 | 73,23 | 70,82 |
| Bỏ IMDb, Yelp, Amazon, SST-2 | 72,40 | 73,31 | 72,01 |

Lịch sử thêm 2,24 điểm trên toàn bộ, khoảng tin cậy 0,73 đến 3,66. Khi bỏ nhóm cảm xúc, phần thêm còn 0,91 điểm và khoảng −0,88 đến 2,58 chứa 0. Tên nguồn ở đây còn được chọn nhờ checkpoint cũ có ngân sách lớn hơn.

Do đó mức tiết kiệm 460 lần tham số không phải công của expert cũ. T5 gốc kèm lớp đầu ra cũng tiết kiệm như vậy. Câu "nền tảng có bằng chứng mạnh nhất" chỉ đúng cho họ cảm xúc.

## Chỗ hổng 2: lý thuyết nói ít hơn bài viết

### Lập luận d/n xuống k/n không khớp thí nghiệm

Lập luận này cần học một đầu ra có k chiều, với k nhỏ hơn nhiều so với d. Lớp đầu ra trong repo vẫn đọc đủ 1.024 chiều, dù đặt trên T5 gốc hay trên expert cũ. Số hệ số phải học bằng nhau, nên sự khác biệt giữa hai bên không thể đến từ việc giảm số chiều.

Cách giải thích hợp lý hơn là expert cũ làm các lớp tách nhau rõ hơn, nên 128 mẫu đủ để tìm ranh giới. Đây là giả thuyết kiểm tra được. Các định lý về biểu diễn chung cũng giả định nhiều task nguồn đủ đa dạng, còn ở đây mỗi lần chỉ dùng một nguồn.

### Điều kiện hạng thấp không dùng được làm tiêu chí

Bài viết gọi bất đẳng thức Eckart–Young là điều kiện rõ ràng và kiểm chứng được. Tôi đã tính nó trên LoRA thật trong `o4_readout/draws/weights`: 144 phép chiếu, 10 cặp, hai chiều seed. Bảng là phần năng lượng còn thiếu sau khi học thêm hạng 2, trung bình hai chiều.

| Nguồn và đích | Học độc lập | Nguồn cộng phần dư, hệ số 1 | Nguồn cộng phần dư, hệ số tối ưu |
|---|---:|---:|---:|
| Yelp và Yelp, khác seed | 0,26 | 0,81 | 0,26 |
| Amazon và Amazon, khác seed | 0,24 | 0,74 | 0,24 |
| Yelp và Amazon | 0,24 | 0,77 | 0,24 |
| IMDb và Yelp | 0,26 | 1,04 | 0,26 |
| MNLI và RTE | 0,29 | 0,87 | 0,29 |

Với hệ số 1, phần dư thắng ở **0 trên 144 phép chiếu trong cả 20 lượt**, kể cả khi nguồn và đích là cùng một task. Khi được chọn hệ số tối ưu, hệ số gần như về 0 và hai cột bằng nhau.

Lý do là có rất nhiều bộ trọng số cho cùng một hành vi. Hai LoRA của cùng task chỉ có cosine khoảng 0,05. Vì vậy "cập nhật lý tưởng của task đích" không phải là một đối tượng duy nhất để trừ đi. Hơn nữa, đích là LoRA hạng 8 thì học độc lập hạng 8 luôn có sai số 0 theo thước đo này.

**Kết quả này không bác bỏ xếp chồng.** Nó bác bỏ việc biện minh hoặc chọn nguồn bằng hiệu trọng số. "Phần còn thiếu" phải được định nghĩa bằng hành vi: sau khi có nguồn và đầu ra tốt nhất, thêm hạng k giảm được bao nhiêu lỗi trên câu chưa học. Bài viết có nhắc hạn chế của chuẩn Frobenius, nhưng hạn chế này đủ nặng để bỏ hẳn công thức khỏi phần động lực.

## Chỗ hổng 3: vùng cần phần dư có thể rất hẹp

Phần dư kế thừa chỉ đáng dùng khi hai điều cùng đúng: nguồn cũ có ích hơn T5 gốc, và lớp đầu ra chưa đủ. Bảng dưới là tám task đáng chú ý trong 14 task đã đo, đơn vị điểm phần trăm. Cột cuối là LoRA mới đọc bằng chuỗi nhãn trừ phương án đầu ra tốt nhất được chọn trên tập học.

| Task | Thêm quyền dùng nguồn so với T5 gốc | LoRA mới trừ phương án đầu ra |
|---|---:|---:|
| Yelp | +8,5 | −4,0 |
| Amazon | +9,7 | −11,3 |
| SST-2 | +3,8 | −1,4 |
| WiC | +4,2 | −3,3 |
| RTE | +2,3 | +0,2 |
| COPA | +3,7 | +1,7 |
| Yahoo | +1,4 | +12,0 |
| DBpedia | 0,0 | +5,0 |

Sáu task còn lại là CB, QQP, BoolQ, IMDb, AG News và MultiRC. Ở đó nguồn cũ thêm nhiều nhất 0,2 điểm và LoRA mới hơn nhiều nhất 0,7 điểm.

Task có nguồn tốt thì đầu ra đã gần đủ. Task cần học thêm rõ nhất là Yahoo và DBpedia, nhưng nguồn cũ giúp ít hoặc không giúp. COPA chỉ có 100 câu kiểm tra nên chưa nói được gì.

Cột cuối có thể đánh giá thấp LoRA mới, vì LoRA mới chưa được học lớp đầu ra riêng. Do đó tôi chưa kết luận vùng này trống. Tôi kết luận đây là điều phải đo trước tiên.

## Các điểm nhỏ hơn cần sửa

- **Câu hỏi thứ nhất trong thí nghiệm không kiểm tra được điều cần hỏi.** Trên Amazon, expert cũ chỉ kèm đầu ra đã đạt 59,64, hơn LoRA hạng 8 đạt 44,92. Phép so "nguồn cộng hạng 2" với "hạng 8" có thể thắng dù phần dư không làm gì. Phải so "nguồn cộng hạng 2" với "T5 gốc cộng hạng 2" và với "nguồn chỉ kèm đầu ra".
- **Câu hỏi trung tâm hứa quá nhiều.** "Độ phức tạp cần học thêm giảm dần" cần đo theo chiều dài chuỗi. O4 chỉ có vài họ task và một họ cảm xúc rõ rệt, nên khó cho thấy xu hướng này.
- **Bất biến là khi đi đúng đường.** Kiến trúc mới giữ hành vi cũ tốt ngang bản cô lập ban đầu, không tốt hơn. Lỗi định tuyến vẫn còn nguyên.
- **Lớp đầu ra chỉ chọn trong tập nhãn cho trước.** Nếu bài vẫn nói về mô hình sinh, cần một dạng đầu ra giữ khả năng sinh. Bài viết đã nêu đúng điểm này.
- **Lợi ích cho task tương lai chưa có tín hiệu chắc.** Yelp hơn IMDb 5,90 điểm trên Amazon, khoảng −0,52 đến 12,33. Khi cho hệ thống tự chọn, phần thêm còn 3,47. Đây là hướng dễ kéo bài đi xa, nên để ở phần thảo luận.

## Tính mới

Bảng bốn lựa chọn không phải là điểm mới. [Learn to Grow](https://proceedings.mlr.press/v97/li19m.html) đã có dùng lại, thích nghi hoặc tạo mới. [SAFM](https://aclanthology.org/2026.eacl-long.37/) đã chọn giữa thêm adapter, dùng lại adapter hoặc thêm adapter rỗng, và ưu tiên hai lựa chọn sau. [LiteLoRA](https://icml.cc/virtual/2026/75877) học cổng quyết định thêm hay dùng lại, giảm 20 đến 70% số adapter. Bài đó đã có mặt ở một workshop của ICML 2026, không chỉ là bản thảo arXiv. [Stacked LoRA](https://aclanthology.org/2025.ijcnlp-srw.4/) đã cộng các adapter đóng băng.

[TORA](https://arxiv.org/html/2610.01702v1) dùng hình học của LoRA để chọn nguồn, trên DistilBERT hạng 64. Trong thiết lập T5 của mình, cosine trọng số rất nhỏ nhưng thứ hạng của nó vẫn nhận đúng task 28 trên 30 lần, nên cách làm của họ có cơ sở. Kết quả hạng thấp ở trên chỉ bác bỏ phép trừ trọng số, không bác bỏ việc xếp hạng nguồn bằng trọng số. (Sửa ở turn7.)

Tôi không mở được trang GeoRoute do giới hạn truy cập arXiv, nên chưa kiểm chứng lại bốn nhận định về bài đó.

Phần còn có thể là của mình: **tách phần lỗi do cách đọc đầu ra khỏi phần lỗi do biểu diễn còn thiếu, rồi chỉ cấp LoRA cho phần thứ hai.** Tôi chưa tìm thấy bài nào làm đúng việc này trong những bài đã xem, nhưng chưa rà đủ để khẳng định là mới.

## Nên làm gì tiếp

Thí nghiệm đề xuất có 17 cấu hình phải huấn luyện. Với sáu cặp và bốn lần lặp, đó là 408 lượt. Nên chia làm hai bước.

**Bước 1, không huấn luyện LoRA nào.** Với các LoRA 128 mẫu đã lưu, học cùng một loại lớp đầu ra cho T5 gốc, nguồn cũ và LoRA mới trên 14 task. Tách câu dùng học LoRA khỏi câu dùng học đầu ra nếu có thể. Bước này lấp chỗ hổng 1 và cho biết vùng cần phần dư có tồn tại không.

**Bước 2, chỉ trên các task mà LoRA mới vẫn thắng ở bước 1.** So bốn cấu hình với cùng lớp đầu ra:

| Cấu hình | Vai trò |
|---|---|
| T5 gốc cộng hạng 2 | Cùng số tham số mới, không có lịch sử |
| Nguồn cũ với α học được, cộng hạng 2 | Phương án đề xuất |
| LoRA độc lập hạng 8 | Mốc ban đầu |
| LoRA độc lập hạng 10 | Cùng tổng hạng với phương án đề xuất |

Thêm nguồn xáo nhãn nếu phương án đề xuất thắng.

**Quy tắc dừng.** Nếu ở bước 1 lớp đầu ra trên T5 gốc hoặc nguồn cũ đã ngang LoRA mới ở gần hết các task, bỏ phần dư và viết bài quanh câu hỏi khi nào không cần LoRA mới. Nếu phương án đề xuất không hơn "T5 gốc cộng hạng 2", lịch sử không giúp việc học thêm và phần kế thừa chỉ nên nói về dùng lại.

## Cách phát biểu tôi đề nghị

> Khi task mới đến, phần lỗi nào chỉ do cách đọc đầu ra, phần nào do biểu diễn còn thiếu, và expert cũ giảm được phần thứ hai bao nhiêu so với backbone gốc?

Câu hỏi này giữ đúng hai mục tiêu của bài: đường cũ không đổi, và task mới học tốt hơn nhờ cái cũ. Nó cũng có thể bị số liệu bác bỏ, điều mà bản SigRoute trước đây thiếu.

## Cách kiểm chứng

Số liệu O4 lấy từ `output/acquisition`, `output/cl_axis` và `Ho_so_ke_thua_LoRA/04` và `05`. Phép tính hạng thấp là của tôi, mã ở `tieu_chi_hang_thap.py`, kết quả ở `ket_qua_hang_thap.txt`. Các LoRA này dùng 128 mẫu, seed 27 và 47 khác nhau cả ở khởi tạo lẫn 96 câu học.

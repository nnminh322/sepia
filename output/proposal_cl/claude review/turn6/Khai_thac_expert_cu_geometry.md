# Khai thác expert cũ: khởi tạo, geometry hay ràng buộc

29 thg 12, 2026 · @Nguyễn Nhật Minh

**Nên dùng geometry, nhưng không dùng phương pháp của paper 2603.28764.** Paper đó đưa ra một thước đo để so hai mạng. Nó không có loss, không có teacher và không chuyển giao gì cho task mới.

**Cách khai thác có cơ sở nhất là biến expert cũ thành một ràng buộc còn tác dụng khi học xong, thay vì một điểm xuất phát.** Trong kiến trúc đã chọn, điều này nghĩa là giữ expert cũ trên đường tính, học phần dư, và phạt phần dư khi nó làm đổi biểu diễn mà dữ liệu task mới không đòi hỏi.

**Giới hạn cần chấp nhận:** khi dữ liệu task mới rất nhiều, không cách nào trong số này đảm bảo tăng điểm cuối. Đóng góp nên được phát biểu ở vùng ít và vừa dữ liệu, cùng với số tham số phải thêm.

## Vì sao khởi tạo mất tác dụng còn ràng buộc thì không

Khởi tạo chỉ đổi nơi bắt đầu. Nếu dữ liệu đã xác định nghiệm, mọi điểm bắt đầu đều đi về cùng một chỗ. Ràng buộc đổi chính bài toán, nên vẫn còn sau bao nhiêu bước cũng được, và chỉ yếu dần khi có thêm dữ liệu.

Tôi kiểm tra bằng hồi quy tuyến tính 64 chiều, nguồn gần đích. Bảng là sai số tương đối, thấp hơn là tốt hơn:

| Số mẫu | Cách dùng nguồn | 10 bước | 100 bước | 10.000 bước |
| --: | --- | --: | --: | --: |
| 128 | Học từ 0 | 0,503 | 0,860 | 0,870 |
| 128 | Khởi tạo từ nguồn | 0,449 | 0,860 | 0,870 |
| 128 | Kéo về nguồn | 0,071 | 0,071 | 0,071 |
| 2.048 | Học từ 0 | 0,031 | 0,031 | 0,031 |
| 2.048 | Khởi tạo từ nguồn | 0,031 | 0,031 | 0,031 |
| 2.048 | Kéo về nguồn | 0,023 | 0,023 | 0,023 |

Khi nguồn xa đích và có 2.048 mẫu, cả ba cách đều đạt 0,011. Mô phỏng này là trường hợp thuận lợi, vì độ mạnh của ràng buộc được đặt đúng theo độ lệch thật. Khi số mẫu ít hơn số chiều, khởi tạo vẫn giữ được một phần lợi ích.

Hình dạng này khớp với Yelp sang SST-2 trong repo: hơn 69,79 điểm ở bước 8, chỉ còn 0,17 ở bước 32. [Pre-Train Your Loss](https://arxiv.org/pdf/2205.10279) cũng lập luận rằng chỉ khởi tạo là cách chuyển giao yếu. Họ thấy ràng buộc học từ nguồn có ích nhất ở lượng dữ liệu trung bình.

## Geometry đóng vai trò gì

**Cần nói lại chính xác hơn điều tôi viết trước đây.** Expert cũ là một hàm của câu đầu vào, nên nó không thêm thông tin về nhãn mà câu chưa có. Nó làm thông tin đó dễ đọc hơn với một đầu ra đơn giản và ít mẫu. Geometry quyết định độ dễ đọc này. Vì vậy “geometry của biểu diễn liên quan đến khả năng dùng tri thức” là đúng, còn “geometry là tri thức” thì quá mạnh.

Geometry có một lợi thế thật so với trọng số. Hai LoRA của cùng một task chỉ có cosine khoảng 0,05, nên kéo trọng số mới về trọng số cũ gần như vô nghĩa. Quan hệ gần xa giữa các câu thì không đổi khi xoay không gian ẩn. Nếu cần một ràng buộc, nên đặt nó lên biểu diễn.

### Paper 2603.28764 dùng được đến đâu

[Paper](https://arxiv.org/pdf/2603.28764) đề xuất Metric Similarity Analysis: kéo metric từ lớp ẩn về không gian đầu vào rồi so hai mạng. Có ba lý do không nên đưa vào bài:

- Nó trả lời “hai mạng có tính giống nhau không”, không trả lời “mạng cũ giúp task mới bao nhiêu”. Nhãn của task mới không xuất hiện trong công thức.
- Nó cần biết đa tạp đầu vào và đạo hàm theo tọa độ trên đó. Tác giả nêu đây là hạn chế với dữ liệu nhiều chiều. Văn bản rời rạc còn khó hơn.
- Reviewer từng chê bài cũ có toán phức tạp mà không chứng minh lợi ích. Thêm hình học Riemann ở đây sẽ lặp lại đúng lỗi đó.

## Thử trên biểu diễn thật của 14 task O4

Tôi giữ nguyên các biểu diễn đã lưu và mã hóa lại câu bằng encoder T5 gốc. “Ghép” là cộng ma trận tương đồng của expert cũ vào của T5 gốc, chọn tỷ lệ bằng lỗi leave-one-out trên tập học. Tất cả dùng cùng một loại đầu ra.

| Số mẫu | T5 gốc | Chỉ expert cũ | Chọn một trong hai | Ghép | Ghép trừ T5 gốc, khoảng 95% |
| --: | --: | --: | --: | --: | --: |
| 16 | 57,28 | 60,26 | 61,97 | 61,94 | +4,66 (1,13 đến 8,86) |
| 32 | 63,71 | 65,05 | 67,28 | 67,23 | +3,52 (0,57 đến 7,65) |
| 64 | 68,15 | 69,23 | 71,20 | 71,16 | +3,02 (0,54 đến 6,13) |
| 128 | 71,33 | 72,08 | 73,03 | 73,42 | +2,09 (0,20 đến 4,38) |

Ba điều rút ra:

1. **Geometry của expert cũ có ích, và lợi ích giảm khi thêm dữ liệu.** Điều này đúng với dự đoán của lý thuyết.
2. **Lợi ích gần như nằm trọn trong nhóm cảm xúc.** Với 10 task còn lại, phần thêm ở 128 mẫu là 0,24 điểm, khoảng −0,76 đến 1,26.
3. **Ghép không hơn chọn một trong hai một cách đáng kể.** Chưa có lý do cho một công thức trộn geometry phức tạp.

### Geometry có giúp chọn nguồn không

Tôi đo 37 cặp nguồn và đích, chỉ dùng 128 câu học, rồi xem đại lượng nào dự báo được lợi ích trên tập kiểm tra.

| Đại lượng | Dùng nhãn task mới | Tương quan hạng, 37 cặp | Ngoài nhóm cảm xúc |
| --- | --- | --: | --: |
| Độ giống giữa expert cũ và T5 gốc (CKA) | Không | −0,49 | −0,26 |
| Láng giềng của câu có giữ nguyên không | Không | −0,46 | −0,32 |
| Mức tăng độ khớp giữa geometry và nhãn | Có | +0,64 | +0,52 |
| Mức tăng tỷ lệ láng giềng cùng nhãn | Có | +0,69 | +0,55 |
| Mức giảm lỗi leave-one-out, không dùng geometry | Có | +0,66 | +0,50 |

Geometry chỉ dự báo tốt khi gắn với nhãn của task mới. Khi đó nó ngang với việc đo lỗi trực tiếp. Vì vậy, **geometry nên là thứ được chuyển giao, không nên là một tiêu chí chọn nguồn mới.**

Các expert cũ ở đây học nhiều dữ liệu hơn 128 mẫu và tên nguồn đã được chọn trước nhờ nhãn. Lợi ích thực tế trong chuỗi có thể thấp hơn. Đây cũng là biểu diễn đóng băng, chưa phải kết quả huấn luyện LoRA mới.

## Thiết kế tôi đề nghị

Gọi biểu diễn của expert cũ là h\_s, của expert cũ cộng phần dư là h\_t. Loss khi học task mới:

```latex
\mathcal L = \mathrm{CE}\big(g_t(h_t(x)),\,y\big) + \lambda\, \big\| P\,(K_{h_t} - K_{h_s})\,P \big\|_F^2
```

K là ma trận tương đồng giữa các câu trong batch. P giữ lại những hướng của expert cũ có ích cho nhãn task mới. λ chọn bằng lỗi trên câu giữ lại, và được phép bằng 0.

| Cách khai thác | Còn tác dụng khi học xong | Rủi ro chính | Vai trò |
| --- | --- | --- | --- |
| Khởi tạo từ expert cũ | Hầu như không khi đủ mẫu | Chỉ nhanh hơn | Đối chứng |
| KD theo xác suất từng câu | Có | Trên Amazon, xáo teacher trong cùng nhãn vẫn đạt 43,63 so với 43,28 | Bỏ |
| Expert cũ trên đường tính, học đầu ra | Có | Biểu diễn thiếu thì không sửa được | Nền bắt buộc |
| Thêm phần dư, không ràng buộc | Có một phần | Ít mẫu thì phần dư có thể phá biểu diễn tốt | Đối chứng |
| Thêm phần dư, ràng buộc geometry | Có | Giữ cả phần sai của nguồn | Phương án thử |

**P là phần cần nhất.** IMDb chỉ học tốt và xấu, còn Yelp cần năm mức. Giữ toàn bộ geometry của IMDb có thể cản việc tách “tốt” và “rất tốt”. Nếu phương án có P không hơn phương án giữ toàn bộ, nên bỏ P để bài đơn giản hơn.

## Tính mới

Bản thân ý tưởng ràng buộc bằng geometry không mới. [Adaptive Feature Transfer](https://arxiv.org/html/2406.07337v1) đã thêm loss trên ma trận tương đồng và học trọng số để bỏ đặc trưng không cần. Đây là đối thủ gần nhất, nhưng họ không làm học liên tục và phần tôi đọc không có thí nghiệm LoRA.

Trong học liên tục, các bài tôi xem dùng geometry để chống quên. [SPMA](https://arxiv.org/pdf/2603.20036) giữ khoảng cách giữa các câu neo cũ, còn [SAE-FD](https://arxiv.org/pdf/2605.25525) giữ đặc trưng thưa trên câu neo. Với expert cô lập, mục tiêu này không cần thiết vì đường cũ vốn không đổi.

Khoảng có thể nhận là: **expert cũ bất biến làm ràng buộc cho phần dư của task mới, không lưu dữ liệu cũ, và tự tắt khi nguồn không giúp.** Tôi mới tìm nhanh, nên cần rà kỹ hơn trước khi viết là mới.

## Thử gì trước

Vẫn nên học đầu ra cho LoRA mới trước, như đã đề nghị ở lượt trước, vì bước đó cho biết task nào cần phần dư. Sau đó chạy một phép thử nhỏ:

- **Cặp:** Yelp sang Amazon và MNLI sang RTE, 128 mẫu, ba seed.
- **Ba nhánh huấn luyện:** khởi tạo từ expert cũ, phần dư không ràng buộc, phần dư có ràng buộc geometry. Tổng cộng 18 lượt.
- **Mốc không cần huấn luyện LoRA:** expert cũ kèm đầu ra.
- **Cách so:** cùng đầu ra, cùng hạng phần dư, chấm khi loss đã ổn định, không chấm ở bước sớm.

**Đi tiếp** nếu ràng buộc hơn cả ba đối thủ khi đã học xong. Khi đó mới thêm nguồn xáo nhãn, mức 32 và 512 mẫu, và một cặp không liên quan để xem λ có về 0 không.

**Dừng** nếu expert cũ kèm đầu ra đã ngang bằng. Khi đó đóng góp là dùng lại biểu diễn và biết khi nào không cần LoRA mới, không cần thêm loss geometry.

## Nguồn số liệu

Mã và kết quả nằm trong `claude review/turn6`: `khoi_tao_hay_tien_nghiem.py`, `ma_hoa_o4.py`, `thu_hinh_hoc.py` và các tệp `ket_qua`. Biểu diễn decoder lấy từ `output/o4_readout/features`. Cả 4.463 câu khớp mã băm prompt của repo; 104 câu lệch cách cắt token so với bản gốc. Số KD lấy từ `Ho_so_ke_thua_LoRA/02`.

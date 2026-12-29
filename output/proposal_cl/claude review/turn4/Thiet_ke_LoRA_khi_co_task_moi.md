# Thiết kế LoRA khi có task mới

29 thg 12, 2026 · @Nguyễn Nhật Minh

Lý thuyết ủng hộ **xếp chồng một tầng, có hệ số**: đóng băng một expert cũ, học một LoRA nhỏ cho phần còn thiếu, và học một hệ số để tắt expert cũ khi nó không hợp. Lợi ích có điều kiện: task mới phải gần task cũ, và dữ liệu đủ để học phần còn thiếu nhưng chưa đủ để học lại cả task. Đây vẫn là thiết kế một đường suy luận cho mỗi task, nên giữ được ưu điểm chống quên đã có.

## Năm cách thiết kế

| Thiết kế | Chống quên | Kế thừa | Nhận định |
| --- | --- | --- | --- |
| 1. Mỗi task một nhánh độc lập | Tuyệt đối nếu route đúng | Không | Baseline bắt buộc |
| 2. Nhánh riêng, khởi tạo từ expert cũ | Như trên | Chủ yếu lúc đầu và khi ít dữ liệu | Lợi ích dễ biến mất |
| 3. Dùng lại nguyên expert cũ | Tuyệt đối nếu không sửa | Tối đa, nhưng không học được cái mới | Tốt khi hai task gần như là một, hoặc chỉ khác nhãn |
| 4. **Xếp chồng αM\_s + BA** | Tuyệt đối nếu route đúng | Còn lại trong kiến trúc | **Nên chọn để thử** |
| 5. Ghi tiếp lên cùng một LoRA | Không đảm bảo | Có | Không nên, quay lại đúng vấn đề quên |

## Lý thuyết nói gì

Gọi M\_s là cập nhật của expert cũ, M\_t là cập nhật lý tưởng của task mới, và BA là phần hạng r được học. Mọi thiết kế chỉ khác nhau ở **tập nghiệm** mà task mới được phép chọn và **điểm xuất phát** trong tập đó.

| Thiết kế | Cập nhật của task mới | Sai số không thể giảm |
| --- | --- | --- |
| Nhánh độc lập | BA, bắt đầu từ 0 | Phần của M\_t vượt quá hạng r |
| Khởi tạo từ expert cũ | BA, bắt đầu từ M\_s | Giống hệt nhánh độc lập |
| Xếp chồng có hệ số | αM\_s + BA, M\_s đóng băng | Phần của M\_t − αM\_s vượt quá hạng r |
| Giữ A cũ, học B | B·A\_s | Phần của M\_t nằm ngoài các đặc trưng A\_s đọc |

Từ bảng này có bốn hệ quả:

1. **Khởi tạo không mở rộng được điều model có thể học.** Nó chỉ đổi điểm xuất phát. Với đủ dữ liệu và đủ bước, lợi thế mất dần. Khi ít dữ liệu, các hướng mà dữ liệu mới không chạm tới vẫn giữ giá trị cũ, nên lợi thế còn lại, hoặc gây hại nếu nguồn sai. Điều này khớp với kết quả Yelp → SST-2: +69,79 ở bước 8 và +0,17 ở bước 32.
2. **Xếp chồng thay đổi bài toán.** Nhánh mới chỉ phải học phần còn thiếu. Nó có lợi khi phần còn thiếu đơn giản hơn cả task.
3. **Hệ số α là chốt an toàn.** Khi α = 0, thiết kế trở về nhánh độc lập. Vì vậy tập nghiệm của nó luôn chứa nhánh độc lập, dù với ít dữ liệu vẫn có thể ước lượng α sai.
4. **Ghi đè lên LoRA cũ gây quên.** Quanh nghiệm cũ, mức mất xấp xỉ ½·δᵀHδ, với δ là thay đổi và H là độ cong loss của task cũ. Muốn không quên, δ phải nằm ngoài các hướng task cũ đang dùng. Phần không gian đó hẹp dần khi thêm task.

### Khác nhau về hàm, không phải về tham số

Không nên quyết định bằng độ giống giữa hai ma trận LoRA. Trong số đo của bạn, hai LoRA học cùng task nhưng khác seed chỉ có cosine 0,05, còn Yelp và Amazon là 0,03. Hai LoRA có thể làm cùng một việc bằng tham số rất khác. Cần đo trên dữ liệu của task mới: sau khi dùng expert cũ, còn thiếu bao nhiêu.

## Mô phỏng kiểm tra dự đoán

Tôi dùng mô hình tuyến tính 32 chiều, mọi nhánh học hạng 4, 4.000 bước, trung vị của 24 lần lặp. Số trong bảng là sai số so với nghiệm đúng, càng thấp càng tốt. Mức 1 tương đương không học gì.

| Quan hệ với task cũ | Số mẫu | Độc lập | Khởi tạo từ cũ | Xếp chồng có hệ số | Giữ A cũ, học B |
| --- | --- | --- | --- | --- | --- |
| Task cũ cộng một phần nhỏ | 16 | 0,67 | 0,27 | **0,18** | 0,22 |
| Task cũ cộng một phần nhỏ | 256 | 0,109 | 0,109 | **0,004** | 0,154 |
| Cùng đặc trưng, khác đầu ra | 16 | 0,67 | 0,81 | 0,83 | **0,03** |
| Cùng đặc trưng, khác đầu ra | 256 | 0,003 | 0,003 | 0,003 | 0,002 |
| Không liên quan | 16 | **0,67** | 1,30 | 0,70 | 1,24 |
| Không liên quan | 256 | 0,003 | 0,003 | 0,003 | 0,892 |

- **Không có thiết kế nào thắng ở mọi quan hệ.** Cấu trúc đúng phụ thuộc vào việc task mới khác task cũ ở chỗ nào.
- **Hệ số α ngăn được phần lớn chuyển giao âm khi hai task không liên quan.** Với 16 mẫu, xếp chồng với α cố định bằng 1 có sai số 1,45. Học α đưa số này về 0,70, gần nhánh độc lập.
- **Khi rất ít dữ liệu, xếp chồng chỉ ngang với dùng thẳng expert cũ.** Ở quan hệ đầu tiên với 16 mẫu, cả hai đều có sai số khoảng 0,17 đến 0,18. Phần học thêm chưa đóng góp gì.
- **Khi nhiều dữ liệu, lợi thế chủ yếu là do hạng lớn hơn.** Xếp chồng dùng tổng hạng 8. Với 256 mẫu, nhánh độc lập hạng 8 đạt 0,005, gần bằng 0,004.
- **Lợi ích riêng của xếp chồng nằm ở khoảng giữa.** Với 64 mẫu, xếp chồng đạt 0,021, nhánh độc lập hạng 8 đạt 0,034, và dùng thẳng expert cũ là 0,17.
- **Ghi đè gây quên ngay cả khi hai task gần nhau.** Sai số trên task cũ lên khoảng 0,21, và khoảng 1,9 khi hai task không liên quan.

Đây là mô hình tuyến tính do tôi tự đặt quan hệ giữa các task. Nó kiểm tra logic, chưa phải bằng chứng trên T5. Mã nằm trong mo\_phong.py.

## Công trình gần nhất

| Công trình | Đã làm | Khác với đề xuất |
| --- | --- | --- |
| [What Adapter Reuse Buys, 2026](https://arxiv.org/abs/2612.27687) | Khởi tạo từ adapter cũ trên 12 task SuperNI: lợi sớm, không tăng điểm cuối. Chọn nguồn ngẫu nhiên đã được 68% lợi ích | Dùng OFT, chỉ xét khởi tạo, không xếp chồng |
| [MoCL, 2024](https://arxiv.org/html/2404.00790v1) | Đóng băng module cũ, cộng có trọng số với module mới khi train | Trọng số lấy từ độ giống của input, không từ phần task mới còn thiếu |
| [MoCL-P, 2024](https://arxiv.org/html/2406.18708v1) | Học module mới rồi bỏ nếu trọng số thấp | Quyết định sau khi đã train xong |
| [SD-LoRA, ICLR 2025](https://arxiv.org/html/2501.13198v3) | Cộng các LoRA cũ với hệ số học được và thêm hướng mới | Một model chung cho mọi task, nên đổi hệ số có thể đổi cả task cũ. Làm trên ảnh |
| [TreeLoRA, ICML 2025](https://arxiv.org/html/2506.10355v1) | Xếp task vào cây theo độ giống gradient | Độ giống gradient, không đo lợi ích trên task mới |

Hai điều rút ra:

- **Đừng lấy “khởi tạo từ expert cũ” làm contribution chính.** Bài đầu tiên đã công bố gần đúng hiện tượng bạn thấy ở Yelp → SST-2.
- **Bản thân việc xếp chồng cũng không mới.** MoCL và SD-LoRA đã cộng module cũ với module mới.

## Chỗ còn có thể là mới

> **Khi task mới đến, đo xem sau khi dùng expert cũ còn thiếu gì, rồi mới quyết định cấu trúc của nhánh mới.**

Ý này khác các bài trên ở chỗ quyết định dựa vào phần còn thiếu trên task mới, thay vì độ giống của input hoặc gradient. Tôi mới tìm nhanh, nên cần rà soát kỹ trước khi tuyên bố.

### Quy trình đề xuất

1. Chạy từng expert cũ trên vài chục mẫu của task mới, không train.
2. Tách lỗi thành hai phần: chưa phân biệt đúng, và phân biệt đúng nhưng chưa sinh đúng nhãn.
3. Chọn cấu trúc:

| Phần còn thiếu | Cấu trúc |
| --- | --- |
| Không đáng kể | Dùng lại expert cũ |
| Chỉ sai nhãn | Giữ expert cũ, học lớp đầu ra |
| Thiếu một phần năng lực | Xếp chồng αM\_s + BA |
| Không expert nào giúp được | Nhánh độc lập |

Không nên biến bảng này thành bốn nhánh if-else trong paper. Bốn trường hợp đều nằm trong cùng một công thức: αM\_s, cộng BA, cộng lớp đầu ra. Mỗi thành phần có thể được tắt.

### Vì sao chỉ xếp một tầng

Xếp LoRA lên một LoRA đã xếp chồng làm hạng và chi phí chạy tăng theo độ sâu, và mang theo lỗi của mọi tầng dưới. Với một tầng, suy luận vẫn chỉ chạy một đường với hạng tối đa 2r. Phần lưu thêm cho mỗi task là BA, α và chỉ số của expert nguồn.

## Dấu hiệu từ số liệu thật

- **Yelp → Amazon hợp với xếp chồng.** Expert Yelp dùng thẳng đạt 64,06, còn LoRA học 128 mẫu đạt 45,14. Bắt đầu lại từ 0 đang bỏ phí năng lực này. Expert Yelp có thể được train với ngân sách lớn hơn, nên phải kiểm tra lại.
- **Yelp → SST-2 hợp với học đầu ra.** Expert Yelp đã xếp hạng đúng cảm xúc với AUC 96,6 nhưng không sinh được nhãn Good/Bad.
- **Đối thủ mạnh nhất là expert cũ kèm lớp đầu ra.** Cách này đạt 71,90, còn LoRA mới đạt 70,82 trên 14 task.
- **“Giữ A cũ” trong mô phỏng không dùng được nguyên xưa.** Trên T5, mượn riêng A của Yelp đạt 89,41, thấp hơn học độc lập 91,15. A của LoRA thật chủ yếu mang dấu vết khởi tạo. Bản tương đương hợp lý là giữ cả expert và học đầu ra.

## Thí nghiệm quyết định

Dùng Yelp → Amazon và MNLI → RTE, với 16, 32, 64 và 128 mẫu, 3 seed. Mọi expert nguồn có cùng ngân sách train.

1. Nhánh độc lập hạng r và hạng 2r.
2. Khởi tạo từ expert cũ.
3. Expert cũ kèm lớp đầu ra.
4. Xếp chồng với α học được, nguồn cùng họ.
5. Xếp chồng với nguồn khác họ, để xem α có tự giảm không.

**Đi tiếp** nếu (4) thắng (1) hạng 2r, (2) và (3) khi ít mẫu, trên cả hai cặp. **Dừng** nếu (3) đã ngang (4): khi đó xếp chồng không đem lại gì ngoài việc học đầu ra.

## Giới hạn

Phần lý thuyết xét cập nhật tuyến tính. Với mạng thật, hai cập nhật ở nhiều tầng tương tác với nhau. Với bài “What Adapter Reuse Buys”, tôi chỉ đọc được hai trang tóm tắt, chưa đọc được toàn văn.

# LoRA cũ giúp học ít mẫu đến đâu?

**Quyết định** · Dừng phương án dùng khởi tạo từ cả hai thừa số LoRA làm đóng góp chính. Giữ bài toán kế thừa. Tại 16 mẫu, khởi tạo cùng họ hơn học độc lập trung bình trên cả bốn cặp và hơn nguồn hoán vị ở cả 16 tổ hợp cặp × lượt rút × seed. Tại 128 mẫu, chỉ Amazon còn hơn học độc lập về trung bình. Trên cả Amazon và RTE, head học trên nguồn đóng băng dẫn trước warm start ở mọi mốc trung bình được kiểm tra.

[Đề cương đã khóa](plan.md) · [Giao thức và tái lập](protocol.md) · [Bảng chi tiết](tables.md) · [Kiểm tra thăm dò](probe.md) · [Phân tích lý thuyết và prior work](theory.md)

## 1. Kiểm định chính theo review

Điểm % khi biết task và buộc chọn trong tập chuỗi nhãn chuẩn. Tập test O4 đã lọc, 192 câu mỗi task và 56 ở CB. Mỗi cột trung bình trên hai lượt rút đích × hai seed 7 và 27. Hai checkpoint nguồn thật dùng cùng một tập 128 câu cho mỗi task nguồn. Trực tiếp không huấn luyện trên đích, đã biết tập nhãn. Head dùng cùng nguồn thật đóng băng và học lớp đầu ra residual bằng đúng số mẫu đích. WiC xuất hiện sau CB, nên cột khác họ riêng CB là phép đối chiếu ngoại tuyến.

| Nguồn → đích | Độc lập | Cùng họ | Xáo nhãn nguồn | Khác họ | Trực tiếp | Head |
|---|---:|---:|---:|---:|---:|---:|
| Yelp → Amazon | 44,92 | 56,12 | 48,96 | 50,91 | 56,25 | **59,64** |
| MNLI → RTE | 81,12 | 80,34 | 76,95 | 78,26 | 82,55 | **83,33** |
| MNLI → CB | 93,75 | 93,30 | 91,52 | 94,64 | 82,14 | 92,86 |
| IMDb → Yelp | 43,88 | 40,62 | 42,32 | 49,09 | 40,36 | **60,29** |

Điều kiện đã đặt là hơn độc lập, xáo nhãn và head trên **cả Amazon lẫn RTE**. Không cặp nào trong bốn cặp thắng cả ba đối chứng cùng lúc. Dấu của chênh lệch được tính trước khi làm tròn. Đơn vị sau đây là điểm phần trăm.

- **Yelp → Amazon** thắng học độc lập +11,20 và thắng xáo nhãn +7,16 ở cả bốn tổ hợp. Nhưng so với gọi thẳng Yelp là −0,13, so với head là −3,52. Lợi ích lớn trước học độc lập chủ yếu đã có từ nguồn. Yelp ở đây học 128 mẫu nên không dùng con số 64,06 từ kho expert cũ làm mốc.
- **MNLI → RTE** thấp hơn độc lập 0,78 và thấp hơn head 2,99. Head dẫn trong cả bốn tổ hợp. MNLI dùng trực tiếp đạt 82,55 khi buộc chọn, còn greedy chỉ 61,20 do 28,91% câu sinh ra ngoài bộ nhãn đích.
- **MNLI → CB** cao hơn dùng trực tiếp 11,16 nhưng học độc lập cũng đạt 93,75. Cùng head trên T5 gốc đạt 93,75. Chưa cô lập được lợi ích thêm của MNLI ở ngân sách này.
- **IMDb → Yelp** thấp hơn head 19,66, khoảng bootstrap theo câu từ −24,35 đến −15,10, thua cả bốn tổ hợp. Đây là cặp từ hai nhãn sang năm mức. Phân biệt được cảm xúc chưa bảo đảm sinh đúng mức đánh giá.

Khoảng 95% theo câu cho cùng họ trừ head là [−7,68 đến +0,65] trên Amazon và [−6,12 đến +0,13] trên RTE. Hai khoảng đều chứa 0. Có cơ sở nói **warm start chưa chứng minh ưu thế**. Chưa đủ cơ sở tuyên bố head luôn tốt hơn trên tổng thể. Các khoảng có điều kiện trên đúng lượt train, không đo bất định khi thay nguồn, thay bộ nhãn hay đổi task. [Chênh lệch từng tổ hợp](paired.csv) · [Tóm tắt ghép cặp](deltas.csv).

## 2. Có lặp lại hiệu ứng SST-2 không?

Bảng sau dùng cùng 96 câu test ở mọi mốc, riêng CB dùng 56. Mỗi ô là chênh lệch forced giữa cùng họ và đối chứng. Cột cuối dùng đúng các câu như cột đầu. Điểm của cột cuối vì vậy có thể khác bảng 1. Dữ liệu 16 câu đã có đủ nhãn theo thiết kế.

| Cặp | 16 so độc lập | 16 so xáo | 16 so trực tiếp | 16 so head | 128 so độc lập |
|---|---:|---:|---:|---:|---:|
| Yelp → Amazon | +26,82 | +24,48 | −10,94 | −10,94 | +11,98 |
| MNLI → RTE | +20,31 | +35,94 | 0,00 | −1,04 | −2,60 |
| MNLI → CB | +10,71 | +36,16 | +4,91 | +1,34 | −0,45 |
| IMDb → Yelp | +9,38 | +5,73 | −1,82 | −16,41 | −5,73 |

**Hiệu ứng đầu quá trình có khái quát trong bốn cặp khi mốc so là học từ đầu.** Dấu dương vẫn còn khi buộc chọn. Ví dụ, ở 16 mẫu Amazon, học độc lập sinh ngoài bộ nhãn 79,17% trong khi cùng họ là 0%. Loại bỏ khả năng sinh ngoài bộ vẫn còn chênh 26,82 điểm. Nhưng chỉ CB vượt dùng trực tiếp ở mốc đó. Trong RTE và Amazon, một phần lớn ưu thế đã tồn tại ở bước 0. Đó là lý do cần tách khả năng dùng sẵn khỏi giá trị cập nhật.

**Cùng 8 bước vẫn có thể cho kết luận khác.** Trên RTE, 32 câu × 2 epoch cho lợi thế +0,78, còn 64 câu × 1 epoch cho +11,46. Nhánh độc lập thay đổi từ 81,51 xuống 70,31 trong khi cùng họ chỉ thay đổi từ 82,29 xuống 81,77. Số bước tiết kiệm không tự chuyển thành số nhãn tiết kiệm. Các phép so ngân sách chéo có trong [phân tích ít mẫu](probe.md).

## 3. Cái gì có giá trị chuyển giao?

So cùng một lớp đầu ra trên ba mô hình cố định, cùng số mẫu, cách chọn L2 và fold. Hai nguồn có cùng input nhưng khác liên kết input–nhãn. Cột cuối là phần hơn nguồn xáo, không mặc định đó là lượng tri thức thuần túy.

| Đích | T5 gốc | Nguồn xáo | Nguồn thật | Thật − T5 | Thật − xáo |
|---|---:|---:|---:|---:|---:|
| Amazon | 35,29 | 35,94 | 59,64 | +24,35 | +23,70 |
| RTE | 77,34 | 69,92 | 83,33 | +5,99 | +13,41 |
| CB | 93,75 | 78,57 | 92,86 | −0,89 | +14,29 |
| Yelp | 24,09 | 51,95 | 60,29 | +36,20 | +8,33 |

Trên Amazon, RTE và Yelp, head trên nguồn thật vượt cả T5 lẫn nguồn xáo trong từng tổ hợp. Hai hàng CB và Yelp cho thấy lý do cần cả ba cột. Trên CB, xáo có thể làm hại những khả năng đã có. Trên Yelp, ngay nguồn xáo cũng giúp nhiều. Không thể quy toàn bộ phần tăng cho regularization, cũng không thể quy toàn bộ cho giám sát nguồn.

Ở [phép đổi chéo đầu vào head](theory.md), giữ điểm nhãn T5 và chỉ đổi trạng thái decoder sang Yelp cho Amazon tăng từ 35,29 lên 50,65. Đổi riêng điểm nhãn tăng lên 56,51. Đổi cả hai đạt 59,64. Hai đường mang tín hiệu trùng nhau. Đây là bằng chứng có thể đọc tín hiệu từ trạng thái của mô hình, chưa định vị nơi hình thành tri thức trong mạng.

### Đọc lại sau khi cập nhật

Dùng riêng 64 câu đầu để cập nhật bản sao LoRA. Dùng 64 câu cuối để học một linear head trên trạng thái decoder, trước và sau cập nhật. Không dùng điểm nhãn trong phép kiểm tra này. Mỗi hàng là trung bình trên test đầy đủ. Xem [chênh lệch và kiểm tra theo câu](probe.md).

| Đích | Head trên nguồn | Giữ head cũ sau cập nhật | Khớp lại head sau cập nhật |
|---|---:|---:|---:|
| Amazon | 52,86 | 47,66 | 53,91 |
| RTE | 83,46 | 78,52 | 81,77 |
| CB | 90,62 | 91,52 | 92,41 |
| Yelp | 57,29 | 32,68 | 51,69 |

Trên Yelp, khớp lại khôi phục 19,01 trong 24,61 điểm giảm. Trên Amazon, head sau khi khớp lại gần bằng head trước đó, dù khả năng chọn nhãn trực tiếp của mô hình giảm 8,20 điểm. Giảm điểm ở đầu ra không đủ để kết luận đã mất thông tin. Đây là thăm dò sau khi xem kết quả, không phải phép đo forgetting trên task cũ.

## 4. Vai trò của CL và phạm vi tuyên bố

Giữ nguyên các checkpoint nguồn và chỉ cập nhật bản sao. Mahalanobis sai một trong 1.264 quyết định đích ở N = 128 qua hai lượt rút, có lặp câu test. Khi thay bằng dự đoán thực của expert được gọi, greedy của nhánh cùng họ lần lượt là 56,12 / 80,34 / 93,75 / 39,58. Các điểm này bằng khi biết task. Ở 16 mẫu Amazon, router chỉ còn 96,88% đúng. Xem [lịch sử quyết định](routes.csv). Đây là kiểm tra cục bộ ở thời điểm task đến, chưa đo forgetting cuối toàn bộ chuỗi.

**Đề xuất kiến trúc** · Giữ bất biến đường tính toán của task cũ. Cho phép task mới dùng lại backbone hoặc một LoRA cũ với cách đọc riêng. Trước khi cấp LoRA mới, cần chứng minh việc sửa biểu diễn có lợi hơn cách đọc từ mô hình cố định trên dữ liệu ngoài tập khớp. Chọn nguồn bằng tay và biết sẵn tập nhãn vẫn là hai giả định lớn. Tăng pool tuyến tính vẫn xảy ra trong trường hợp xấu. Với sinh tự do, cần đối chứng thích nghi đầu ra giữ nguyên từ vựng. Đọc thêm [lý thuyết, công trình liên quan và phép bác bỏ](theory.md).

## 5. Kiểm tra dữ liệu và tái lập

64 lượt huấn luyện đích, 320 checkpoint, sáu LoRA nguồn hoán vị. T5-Large, rank 8, q/v, batch 8. Cùng 128 mẫu và 32 bước cho mỗi nguồn, không cân bằng số token. Hai lượt rút train đích không trùng câu ngoại trừ CB trùng 6. Seed 7 và 27 gắn với cả nguồn và đích. Mỗi nguồn chỉ có một tập train. Nguồn theo cấu hình B của O4, đích dùng CE thuần, không KD. Greedy so khớp cả chuỗi token chuẩn gồm EOS, khác EM chuẩn hóa văn bản. Head hữu hạn dùng tập nhãn đã biết. Không suy rộng kết quả sang sinh tự do.

Chạy `bash reproduce.sh report` từ thư mục này để tái tính từ các dự đoán. [Giao thức](protocol.md) mô tả các biến, mức ngân sách và cách tái lập. [CSV tổng hợp](results.csv) · [Từng lượt](per_run.csv) · [Phần thăm dò](addenda.md).

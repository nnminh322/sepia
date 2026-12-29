# Cách đọc và tái lập thí nghiệm

[Thiết kế khóa trước khi chấm](plan.md) · [ID mẫu, hạt giống và hash](design.json) · [Phép kiểm tra phụ](addenda.md)

## Biến can thiệp

T5-Large trên MLX bfloat16. Giữ nguyên backbone. LoRA cho q và v ở 144 phép chiếu, rank 8, hệ số nhân 4, tức α = 32. Mỗi bộ A và B có tổng cộng 2.359.296 tham số. Mỗi cặp là một phép thử tại thời điểm task đích xuất hiện trong O4. Nguồn do người làm thí nghiệm chỉ định trước. Bốn phép thử không ghép thành một lần huấn luyện liên tục. Ví dụ, Yelp làm nguồn cho Amazon là LoRA độc lập trên 128 mẫu Yelp trong kho O4, không phải kết quả của nhánh IMDb → Yelp.

| Đích | Nguồn giả thuyết | Nguồn khác họ | Ánh xạ nhãn trong phiên bản O4 |
|---|---|---|---|
| Amazon | Yelp | MNLI | Cùng năm mức cảm xúc |
| RTE | MNLI | WiC | Ba nhãn xuống hai, O4 dùng contradiction cho nhãn âm của RTE |
| CB | MNLI | WiC | Cùng ba chuỗi nhãn NLI |
| Yelp | IMDb | MNLI | Good/Bad sang năm mức cảm xúc |

WiC đến sau CB nên chỉ là đối chứng ngoại tuyến cho CB. Không dùng WiC trong tập ứng viên định tuyến CB. Cùng số mẫu và bước không bảo đảm cùng lượng thông tin, độ khó, độ dài hay chi phí token. Các nguồn khác họ còn khác cả từ vựng đầu ra và phân bố đầu vào.

Nguồn thật dùng lại checkpoint và log từ [o4_direct](../../o4_direct/). Nguồn xáo nhãn trong [shuffle.py](shuffle.py) hoán vị *câu trả lời giữa các ví dụ* một lần trong từng seed. Giữ nguyên các input, khởi tạo, histogram nhãn, thứ tự batch, chế độ dropout, quy tắc trọng số B, 128 mẫu và 32 bước. Kiểm tra SHA, khởi tạo và danh sách chỉ số theo bước. Nhãn trùng do ngẫu nhiên được giữ lại, thứ tự hoán vị có trong các tệp shuffle_*.json. Đây là phép phá liên kết có hệ thống giữa x và y, khác với đổi tên lớp bằng một song ánh. Độ dài chuỗi nhãn thay đổi theo batch và có thể làm thay đổi mặt nạ dropout thực tế. Một nguồn thật và một hoán vị cho mỗi seed. Không có nhiều lượt rút tập nguồn. Đích không dùng lại dữ liệu nguồn.

- **ind** khởi tạo A ngẫu nhiên, B bằng 0.
- **related, other, shuffle** chép nguyên hai thừa số A và B sang một bản riêng, đặt lại Adam, cập nhật cả hai bằng dữ liệu đích. Không sửa checkpoint cũ.
- **direct_related, direct_other, direct_shuffle, direct_base** áp trực tiếp lên đầu vào đích ở bước 0. Với forced, danh sách đáp án là của đích. Các giá trị này được lặp ở từng ngân sách để tiện ghép cặp, không phải lần train mới.
- **head** cố định nguồn thật. Với mỗi lớp, cộng một hàm tuyến tính có bias của trạng thái decoder tại token mở đầu vào log xác suất cả chuỗi nhãn. Tối ưu multinomial NLL với L2. Theo o4_readout, chọn L2 bằng CV ba fold trên chính N mẫu đích, chọn cả khả năng không sửa gì. Các mức L2 hữu hạn từ 1 đến 10⁻⁵, chia 10 sau mỗi mức. Dùng 3 fold phân tầng với seed tương ứng. Khi lớp hiếm có dưới 3 mẫu, một số fold thiếu lớp và đầu ra vẫn có đầy đủ lớp. Không đọc nhãn test khi chọn. Head có K × 1.025 tham số. Đây là baseline phân loại, có chi phí tính điểm từng nhãn và nhiều lần khớp head, không có khả năng sinh tự do.
- **linear** chỉ dùng trạng thái decoder, **scores** chỉ dùng vector log xác suất các lớp để hiệu chỉnh chính vector đó. Các tiền tố base_ và shuffle_ áp cùng thuật toán lên backbone và nguồn xáo. Không lấy kết quả cao nhất giữa các biến thể làm đối chứng chính.

## Dữ liệu và ngân sách

Dùng các bản chia và prompt O4 trong [lock.py](../../o4_direct/lock.py). Hai lượt rút mới từ train đích, mỗi lượt 128 input duy nhất. Loại trùng nội dung chuẩn hóa với test và support nguồn, kiểm tra token trùng trong task. Hai lượt rút không trùng nhau trừ CB có 250 câu train và trùng 6. Trong mỗi lượt rút, hoán vị sao cho 16 mẫu đầu chứa mọi lớp. Vì vậy kết quả ở N nhỏ có điều kiện phủ nhãn. Không đánh đồng với trường hợp lấy tùy ý 16 câu chưa biết nhãn. Kết hợp đủ hai lượt rút với hai seed 7 và 27. Seed gắn với checkpoint nguồn, hoán vị, khởi tạo, bộ sinh số ngẫu nhiên lúc học và fold cho head. Bốn tổ hợp tái sử dụng cả câu test và một phần nguồn.

| Số câu đích | Số epoch | Số bước | Lượt trình bày ví dụ |
|---:|---:|---:|---:|
|16|2|4|32|
|32|2|8|64|
|64|1|8|64|
|64|2|16|128|
|128|2|32|256|

Dữ liệu lồng nhau, mỗi mốc hai epoch chỉ học đúng N câu. Epoch đầu học các khối 16, 16, 32, 64 theo thứ tự. Trong mỗi khối sắp theo độ dài rồi xáo các batch. Tách bản sao cả trọng số lẫn trạng thái optimizer ở mỗi N để học epoch thứ hai trên đúng tiền tố đó. Nhánh tiếp tục lên N cao hơn xuất phát từ epoch đầu. Do đó các mốc hai epoch là các lần khớp ở những ngân sách khác nhau, không phải checkpoint liên tiếp của một quỹ đạo. Hai mốc trên 64 câu thuộc một quỹ đạo. 32 × 2 và 64 × 1 cùng số bước nhưng khác cả độ đa dạng lẫn thứ tự batch.

Đích dùng CE trung bình theo token trong mỗi câu rồi theo batch, batch 8, dropout 0,1, Adam với tốc độ học A/B là 0,0003/0,0024, clip norm 1. Không KD, không trọng số B để tránh dùng thông tin từ mẫu chưa cấp. Vì vậy đây là mở rộng có đối chứng, không so trực tiếp mức tuyệt đối với pilot SST-2. Cấu hình tối ưu giống nhau giữa các nhánh, chưa có sweep riêng cho warm start.

## Cách đo

Mỗi lớp ứng với một chuỗi token chuẩn gồm EOS. Điểm là tổng log xác suất chuỗi, không chia độ dài. Mọi ứng viên một task có cùng kích thước tensor decoder, bỏ phần đệm khi chấm. Greedy kiểm tra mọi token có thắng argmax theo tiền tố chuẩn hay không. Bởi tính nhân quả, chỉ khi thắng ở toàn bộ vị trí thì greedy mới sinh đúng chuỗi đó. Không sinh câu tự do rồi chuẩn hóa chữ hoa hay dấu câu. Một chuỗi khác cách viết nhưng cùng nghĩa bị tính ngoài bộ chuẩn. Forced chọn điểm cao nhất trong tập chuỗi chuẩn. So head với LoRA bằng forced. Thống kê AUC lấy trung bình không trọng số trên từng cặp lớp, dùng chênh lệch hai log xác suất trên câu thuộc một trong hai lớp. AUC ít nhạy với bias cố định theo lớp nhưng không đảm bảo chọn đúng đáp án.

Gọi Z là tổng xác suất của các chuỗi chuẩn. NLL trên nhãn thật bằng −log Z cộng NLL có điều kiện khi đáp án thuộc bộ chuẩn. Trong CSV, hai phần lần lượt là format_nll và cond_nll, đơn vị nat/câu. Phần đầu đo khối lượng xác suất của bộ nhãn. Phần sau vẫn chịu tác động của prior, độ dài và hiệu chỉnh. Không diễn giải hai phần như hai cơ chế thần kinh độc lập.

Router dùng masked mean encoder T5 tắt adapter, một tâm mỗi task, hiệp phương sai chung OAS của các residual đã trừ tâm lớp, prior đều. Ước lượng từ 128 câu cho mỗi task trước và N câu đích. Mọi nhánh dùng chung quyết định router. Khi đi sai, lấy đầu ra thật của LoRA cũ ở seed đó. routed_emit dùng greedy chuẩn cho LoRA và quyết định phân loại cho head khi đi đúng. routed_forced vẫn cung cấp danh sách lớp thật kể cả khi route sai, chỉ dùng để chẩn đoán. Không có kết luận về BWT hay forgetting cuối chuỗi từ phép thử lúc task đến.

## Đơn vị so sánh và các tệp

- [results.csv](results.csv) có trung bình các tổ hợp, [per_run.csv](per_run.csv) có từng tổ hợp. Các cột accuracy và invalid dùng %. scope=common là 96 câu đầu test O4 hoặc 56 ở CB. scope=full dùng 192 hoặc 56 ở mốc chính. Không gộp hai scope.
- [deltas.csv](deltas.csv) tính a − b trên cùng câu, lượt rút và seed. [paired.csv](paired.csv) giữ chênh lệch riêng từng tổ hợp. Số dương có lợi cho accuracy, bất lợi cho loss và invalid. Khoảng 95% tại mốc chính bootstrap 10.000 lần bằng cách lấy trung bình chênh trên bốn tổ hợp cho mỗi câu rồi lấy lại mẫu theo câu. Khoảng đó chỉ mô tả độ nhạy với tập test, không bao phủ bất định do rút support, seed huấn luyện hay đổi task. Không điều chỉnh nhiều phép thử. Báo số lần dương, cực trị và các điểm hòa.
- [pred/](pred/) lưu ID, y, log xác suất, dự đoán và kết quả head. [runs/](runs/) giữ các batch, loss, gradient norm và hash trọng số. [routes.csv](routes.csv) giữ từng quyết định. [fits.csv](fits.csv) giữ chọn L2. Cache lớn trong ~/Library/Caches/sepia-ag128/transfer4.
- Chạy `bash reproduce.sh report` để tái tính bảng từ dự đoán bằng NumPy và SciPy. `bash reproduce.sh train` dùng cache T5/MLX, checkpoint nguồn và embedding O4 hiện có của repo. Script bỏ qua lượt huấn luyện đã có log khớp. Chạy trong thư mục này.

Phần bổ sung lưu ở [probe.md](probe.md). [probe.csv](probe.csv) và [probe_deltas.csv](probe_deltas.csv) ghi kết quả trước và sau cập nhật LoRA. [fewshot.csv](fewshot.csv) đối chiếu ngân sách thấp với học độc lập ở 128 câu trên tập test chung. [cross.csv](cross.csv) đối chiếu các kênh đầu vào của head. Tách các phép kiểm tra này khỏi điều kiện quyết định trong plan.md. Các checkpoint và vector đầu vào head nằm trong cache. Báo cáo và đầu ra theo câu nằm cùng code để có thể tái tính các chênh lệch khi cache đã bị xóa. Tái lập phân tích từ dự đoán cần Python 3.11 trở lên, NumPy và SciPy.

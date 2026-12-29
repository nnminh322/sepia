# Oracle dùng lại support cũ khi thêm expert

[Kết quả chính](summary.csv) · [Hiệu số ghép cặp](paired.csv) · [Kiểm tra hiệu chỉnh](ablation.csv) · [Tổn thất mỗi bước](risk_summary.csv) · [Phụ lục LaTeX](appendix.tex) · [Quy trình và thứ tự phân tích](plan.md)

**Quyết định nghiên cứu.** Với 24 intent SGD, chưa nên đầu tư vào module phức tạp để ước lượng tác hại của từng expert mới từ dữ liệu cũ đã mất. Ngay khi có toàn bộ support gốc, mức tăng của gate cùng kiến trúc là 0,17–0,56 điểm phần trăm. Điều chỉnh riêng expert mới không cải thiện nhất quán trên test. Phần lớn lợi ích so với local pooling đã có ở baseline dùng hai cách đọc. MiniLM còn dư địa hiệu chỉnh theo ID, nhưng không có bằng chứng cần cơ chế chọn ngữ cảnh riêng từng ID. Nên giữ chẩn đoán mất truy cập và các đối chứng như kết quả thực nghiệm. Chưa đủ bằng chứng để lấy cơ chế này làm đóng góp chính.

## Phép so sánh cùng ngân sách

Cùng encoder đóng băng, cùng thứ tự query trước rồi cặp USER–SYSTEM liền trước, cùng đặc trưng [access_v2](../access_v2/README.md). A là trung bình vị trí query đã contextualize. C là trung bình cả cửa sổ ngắn. 24 intent thêm từng cái. Mỗi intent 46 support và 48 test. Năm seed chọn support và năm thứ tự cho mỗi cặp encoder và penalty, tổng 100 cấu hình, dùng lại 1.152 mẫu test trong 1.014 dialogue. Chỉ đo chọn đúng intent. Không huấn luyện LoRA hay đo câu trả lời.

- Fixed lấy trung bình hai score A,C. Online giữ thống kê gate thu được khi từng intent vào bank. Replay chấm lại tất cả support đã thấy ở mỗi bước, rồi học lại cùng gate bằng nhãn mới. Nhãn chỉ tồn tại khi đúng một cách đọc đúng ID. Oracle được nhìn lại **support**, không được dùng test để điều chỉnh. Nó không phải cận trên lý thuyết.
- Hai đầu ridge hoàn toàn giống nhau ở từng bước. Dự đoán trên support dùng leave-one-out chính xác. Với replay, việc bỏ một mẫu xảy ra khi fit ridge chứ không phải khi đánh giá độ khớp của bộ hiệu chỉnh. Test tách biệt. Các ma trận kernel được tính sẵn để tái lập, mọi phép fit ở bước k chỉ dùng các hàng và cột thuộc k intent đầu tiên.
- Lấy 5.000 bootstrap ghép cặp theo hội thoại test, cố định mô hình. Từng lượt được ghép giữa phương án trước khi lấy trung bình qua seed và order. Không xem 25 lần chạy là 25 bộ test độc lập. [paired.csv](paired.csv) có độ nhạy theo seed và order. Các CI là thăm dò, không hiệu chỉnh nhiều so sánh. Tập test đã dùng từ v1.

| Encoder | α | Local | Fixed | Online | Replay | Replay − Online, CI 95% |
|---|---:|---:|---:|---:|---:|---:|
| T5-Large | 1 | 75,89 | 87,52 | 89,61 | 90,17 | +0,56 [0,22, 0,92] |
| T5-Large | 0,1 | 77,17 | 90,36 | 91,12 | 91,44 | +0,32 [0,04, 0,62] |
| MiniLM | 1 | 87,34 | 89,98 | 90,12 | 90,35 | +0,23 [−0,05, 0,52] |
| MiniLM | 0,1 | 86,22 | 89,88 | 89,89 | 90,05 | +0,17 [−0,12, 0,47] |

## Mất truy cập có giảm không?

Hai cấu hình trọng tâm đã được chọn theo baseline mạnh của v2 trước khi chạy v3. Mọi cột dưới đây theo thứ tự online → replay. Chênh lệch tính trước làm tròn.

| Phép đo | T5-Large α=0,1 | MiniLM α=1 |
|---|---:|---:|
| Tám intent đầu ở bước 8 | 96,85 → 97,09 | 96,35 → 96,61 |
| Cùng tám intent ở bước 24 | 91,65 → 91,99 | 89,00 → 89,48 |
| Mất khi cho 16 ID sau cạnh tranh, giữ điểm cuối cố định | 5,35 → 4,96 | 7,10 → 6,73 |
| Accuracy của ID mới ngay khi vào, trung bình bước 9–24 | 94,34 → 94,39 | 94,625 → 94,651 |
| Mất khi mở riêng ID vừa đến, trung bình bước 9–24 | 0,374 → 0,345 | 0,444 → 0,424 |

Phép mở 16 ID giảm 0,40 [0,11, 0,71] và 0,38 [0,08, 0,71] điểm trên các truy vấn cũ. So với fixed, T5 chỉ giảm từ 5,00 xuống 4,96 điểm. Dùng cả tám intent đầu của năm thứ tự có thể nhạy với thành phần task. Khi chuẩn hóa bằng cách xét mọi tập tám ID gồm ID đúng và bảy đối thủ ngẫu nhiên, mức mất giảm từ 5,43 xuống 5,19 trên T5 và 6,08 xuống 5,88 trên MiniLM. Phép này tính từ hạng của ID đúng với điểm cuối cố định, không huấn luyện lại theo tất cả hoán vị.

Trên 599 lượt chưa có intent đích ở bất kỳ frame trước, replay tăng 0,72 và 0,87 điểm. Trên 553 lượt đã có nhãn đó trong lượt đa frame liền trước, thay đổi −0,12 và −0,46. Phân bố ID khác nhau nên đây chưa phải giải thích nhân quả. Không coi cả tập là chuyển hẳn intent.

## Can thiệp trực tiếp vào expert mới

Tại mỗi bước giữ điểm fixed của mọi ID cũ sau khi fit ridge trên prefix hiện tại. Chọn tỷ lệ context cho riêng ID mới từ 0 đến 1 cách 0,1 và bias tối ưu trên các điểm thay đổi thứ hạng của support. So đúng số mẫu mới được cứu với số mẫu cũ bị giành mất. Ưu tiên bias bằng 0 nếu cùng tối ưu, sau đó chọn đại diện khoảng gần 0 và tỷ lệ gần 0,5. Bản single đặt lại mỗi bước để chỉ đo can thiệp đó. Bản admit giữ các hệ số đã chọn khi thêm ID tiếp theo. Hai bản singlebias, bias chỉ chỉnh hằng số.

| Chẩn đoán single so với fixed | T5 | MiniLM |
|---|---:|---:|
| Số mẫu cũ bị giành trên support mỗi bước, trung bình | 2,40 | 3,05 |
| Trung vị | 2 | 2 |
| Tỷ lệ bước có tối đa hai ca | 57,75% | 53,25% |
| Gain trên support dùng để chọn hệ số | +0,27 | +0,27 |
| Gain trên test ở cùng bước, mọi ID đã thấy | −0,10 | −0,03 |
| Accuracy ID mới, fixed → single | 93,31 → 92,71 | 94,60 → 93,91 |

Mỗi cột tổng hợp 400 lần thêm trong 25 chuỗi, không độc lập. Ít ca hữu ích ở từng bước là một lý do khả dĩ khiến việc fit riêng expert dễ khớp quá mức. Khi tích lũy hệ số qua cả stream, admit chỉ còn 88,50% và 88,87% accuracy cuối. Xem [số liệu T5](t5_risk.csv) và [MiniLM](mini_risk.csv).

## Đối chứng bổ sung

- Group bỏ cùng lúc mọi hàng support của một dialogue khi tính nhãn leave-one-out. Accuracy chính vẫn là 91,44 và 90,35. Extra dùng 46 mẫu khác mỗi ID để fit gate, vẫn giữ 46 mẫu ban đầu để fit ridge. Extra đạt 91,55 và 90,42. Đây là ngân sách 92 nhãn mỗi ID. Không trùng hàng nhưng trùng 36–48 dialogue giữa hai phần support, xem [overlap.csv](overlap.csv).
- Shared, class và stack là các bộ hiệu chỉnh logistic học trên toàn bộ score leave-one-out hiện hành với L2 bằng 1. Shared dùng hai hệ số chung. Class dùng hai hệ số và một bias mỗi ID. Stack học toàn ma trận. Với stack, phép mở thêm ứng viên chỉ hạn chế ai được thắng, các score của đối thủ vẫn được dùng như đặc trưng. Class đạt 90,85 và 91,01. Stack đạt 90,05 và 91,06. Stack giảm mất truy cập MiniLM nhưng accuracy ID mới giảm 0,37 điểm, T5 giảm 1,83 điểm so với online.
- Sau khi thấy MiniLM tốt hơn với class, thử hiệu chỉnh scale và bias theo ID trên điểm trung bình đều (avg_class). Đạt 90,94 và 91,18. Hiệu số class − avg_class là −0,09 [−0,62, 0,44] và −0,17 [−0,47, 0,11]. Hai kênh trùng nhau trong avg_class để giữ tỷ lệ phạt của hướng trọng số bằng nhau. Không có bằng chứng cho lợi ích riêng của việc học hai trọng số.
- Stale lưu score tại thời điểm đến sau block tám ID đầu. Masked chấm lại score nhưng chỉ cho các ID đã tồn tại khi từng mẫu đến tham gia mẫu số softmax. Hai mô hình này dễ thiên lệch về task mới do mất ví dụ âm của ID đến sau trên dữ liệu ban đầu. Kết quả thấp không chứng minh replay là bắt buộc. Cả hai lưu record điểm, không phải baseline không bộ nhớ.
- [ablation.csv](ablation.csv) gồm các đối chứng hậu nghiệm với CI dùng seed bootstrap 2026 của v2. CI trong [paired.csv](paired.csv) dùng 1729. Điểm theo intent nằm ở [per_intent.csv](per_intent.csv).

## Tái lập và kiểm tra

Giữ cấu trúc output/access_v1, access_v2, access_v3. Tái tạo cache v1 và v2 theo tài liệu ở hai thư mục trước. Cần sgd_rows.json và hai file sgd_*_short.npz từ v2, đối chiếu SHA trong [validation.json](validation.json). Dùng môi trường Python đã cài của v2.

    bash output/access_v3/run.sh
    bash output/access_v3/run.sh verify

Lệnh verify dựng bảng từ dự đoán, xác nhận 1.200 vector dự đoán baseline khớp v2, kiểm tra 240 lần fit lại độc lập sau khi bỏ mẫu hoặc dialogue và 100 bài toán tìm bias. Các file model_seed.npz lưu nhãn dự đoán theo key penalty_order_step_method. Hậu tố minus bỏ quyền thắng của ID mới, 8 chỉ cho tám ID đầu thắng, −1 là ngoài tập đánh giá của bước đó. [by_run.csv](by_run.csv) chứa 25 lần chạy mỗi cấu hình và [by_step.csv](by_step.csv) chi tiết các bước 9–24. [appendix.tex](appendix.tex) dùng booktabs, đã kiểm tra biên dịch hai cột. Gói ZIP không kèm dữ liệu gốc hay trọng số encoder.

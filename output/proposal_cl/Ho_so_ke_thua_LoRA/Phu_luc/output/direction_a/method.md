# Hướng A · Huấn luyện expert nhận các câu hỏi được chuyển sang nó

**Quyết định nghiên cứu.** Có một phiên bản đếm đúng tổn hại trên tập lịch sử đã xóa, nếu chấp nhận giới hạn expert mới ở việc chọn câu trả lời. Với LoRA sinh tự do, cùng thông tin chỉ cho cận trên. Mình sẽ dùng phiên bản đếm được để kiểm chứng giả thuyết trước khi đầu tư huấn luyện LLM. Kết quả nhỏ bên dưới chưa đủ để kết luận hướng A có lợi thế.

## 1. Điều cần biết trước khi thêm expert

Đóng băng backbone, expert cũ và cách chấm điểm các expert cũ. Thêm một expert, giữ nguyên quy tắc xử lý hòa điểm, giải mã tất định. Với mỗi câu hỏi cũ, có ba sự kiện khác nhau.

- **Đổi expert.** Router trước và sau khi mở rộng chọn hai expert khác nhau.
- **Có thể mất điểm.** Câu hỏi đổi expert và hệ thống trước đó trả lời đúng.
- **Thật sự mất điểm.** Expert mới trả lời sai trên chính câu hỏi đó. Gọi đây là một lần đúng→sai. Tỷ lệ trong tài liệu dùng mẫu số là toàn bộ câu hỏi cũ, trừ khi ghi rõ.

Nếu chỉ còn chữ ký router và trọng số, xét hai câu p và q có cùng biểu diễn cho router. Hệ thống cũ luôn đáp A, hệ thống mới đáp B trên p và A trên q. Cả hai câu đều chuyển sang expert mới. Hai bộ nhãn lịch sử (A,B) và (B,A) đều cho độ chính xác cũ 50%. Bộ đầu mất một câu đúng, bộ sau mất 0. Các quan sát còn lại có thể giống hệt nhau. Dùng thêm dữ liệu của task mới cũng không phân biệt được hai trường hợp này.

Hệ quả là phải chọn rõ thông tin được giữ trước khi xóa dữ liệu. Nếu cấm giữ cả thống kê có nhãn, thiết kế dưới đây không áp dụng. Nếu còn đếm được 40 câu đúng trong vùng đổi expert thì khoảng 0–40 là điều có thể nói với một LoRA mới tùy ý, ngay cả khi biết chính xác vùng chuyển. Tỷ lệ đổi expert toàn cục còn ít thông tin hơn.

## 2. Thiết kế có thể kiểm chứng bằng đếm

**Phạm vi.** Bắt đầu với phân loại hoặc chọn đáp án. Với mỗi x, bộ sinh cố định đưa ra K phương án phân biệt sau chuẩn hóa. Có tối đa một phương án đúng theo exact match. Câu nào không có đáp án đúng trong danh sách có điểm 0 với mọi lựa chọn. Trên LLM, có thể dùng điểm của backbone đóng băng cho các phương án cho sẵn. Đầu vào của mỗi câu xác định các phương án hợp lệ, không dùng task ID khi suy luận. Đối với câu hỏi mở, cần báo tỷ lệ có đáp án đúng trong top K vì nó chặn trên accuracy.

**Hai quyết định tách biệt.** Trước chuỗi task, cố định hai hàm từ đầu vào.

1. Mã r quyết định vùng router. Mọi câu cùng r phải đi tới cùng expert ở mỗi thời điểm. Ví dụ dùng mã lượng tử hóa từ encoder đóng băng. Mỗi task lưu tần suất của r. Chọn task có tần suất tương đối lớn nhất, hòa thì giữ expert cũ. Việc chọn ai nhận vùng nào hoàn tất trước khi học expert mới.
2. Mã b là phần thông tin mà expert dùng để chọn thứ hạng đáp án. Một expert học một hàm b → j. Cùng thứ hạng có thể trả lời hai câu hoàn toàn khác nhau vì danh sách ứng viên phụ thuộc x. Bảng thử bên dưới dùng danh tính hai lớp có điểm cao nhất làm b. Với trắc nghiệm, có thể dùng thứ tự các phương án và khoảng cách điểm đã lượng tử hóa cố định từ trước.

Điều kiện quan trọng là **cả hai quyết định đều không được phân biệt thêm những mẫu mà thống kê đã gộp**. Nếu giữ router SigRoute liên tục rồi lưu các bin thô hơn, hoặc cho expert xem thêm x để đổi thứ hạng, tính chính xác sẽ mất. Cần so chi phí và chất lượng của phép lượng tử hóa với router gốc. Mã b càng chi tiết càng ít dữ liệu trong từng ô.

### Khi task cũ còn dữ liệu

Giữ riêng một phần train để đo hành vi lịch sử. Trong từng ô (r,b), đếm số câu mà phương án hạng j đúng cho mỗi j, cộng thêm tổng số câu. Sau đó bỏ prompt, nhãn từng mẫu, nội dung ứng viên, embedding từng mẫu và mọi logit từng mẫu. Lưu các số đếm và các hàm quyết định. Có thể cộng dồn qua các task nếu đo theo tổng số mẫu. Để báo chỉ số theo từng task hoặc lấy trung bình đều giữa các task cần giữ riêng hoặc chuẩn hóa theo task.

Ví dụ trong 30 câu ở một ô, số câu đúng theo các hạng 1, 2, 3 là 18, 7, 2. Ba câu còn lại đều thiếu đáp án. Nếu hệ thống đang chọn hạng 1 rồi đổi sang hạng 2, **18 câu cũ đúng→sai, 7 câu sai→đúng, giảm ròng 11 câu**. Nếu lần tiếp theo đổi từ hạng 2 sang 3, số đúng→sai là 7. Không cần biết trước các expert tương lai, chỉ cần biết hạng mà mỗi phiên bản sẽ chọn. Đối với nhiều đáp án được chấp nhận, thay số đếm đơn bằng bảng số lần hạng j đúng và hạng k sai. Khi chấm ROUGE phải định nghĩa lại mức tổn thất và lưu thống kê phù hợp.

### Khi task mới đến

Giữ nguyên phân công của router trong toàn bộ thí nghiệm. Trên các vùng vừa chuyển, tra hạng mà hệ thống **ngay trước lần mở rộng** chọn trong từng ô. Với mỗi trạng thái b và mỗi hạng j, tính hai số.

- Số câu mới trả lời đúng trên phần train hiện tại được chuyển cho expert mới.
- Số câu cũ đúng→sai nếu chọn j. Cộng số câu đúng của hạng cũ ở các ô đã chuyển có cùng b và có hạng cũ khác j. Mọi ô không đổi expert đóng góp 0.

**Học một lựa chọn cho mỗi b để trả lời đúng nhiều câu mới nhất, với tổng số câu cũ đúng→sai không vượt ngân sách B.** Đây là bài toán ba lô nhiều lựa chọn, có thể giải bằng quy hoạch động. Một ngân sách có đơn vị là số câu, không cần thêm KL, ngưỡng teacher, hệ số phân bố hay loss riêng cho router. Nếu hai vùng chung b cần hai hạng cũ khác nhau, ngân sách nhỏ có thể vô nghiệm. Khi đó cần báo chi phí tối thiểu khả thi. Ở bước thứ hai của pilot, chọn lại hạng 1 luôn khả thi.

Ví dụ một thay đổi lấy thêm 6 câu mới và mất 18 câu cũ, thay đổi ở b khác lấy thêm 4 câu mới và mất 2 câu cũ. Ngân sách 3 cho phép thay đổi thứ hai. Đường đi của từng câu vẫn giữ nguyên giữa các phương án huấn luyện.

**Vì sao lưu bảng chung (r,b)?** Hai lịch sử có thể cùng 100 câu đúng, cùng 20 câu đổi expert và cùng 20 câu thuộc b mà expert mới muốn đổi đáp án. Giao của hai tập 20 câu có thể là 0 hoặc 20. Thống kê tách r và b không phân biệt được. Với lớp chính sách cho phép đổi riêng một ô từ j sang k, một truy vấn số đúng→sai cho biết chính xác số câu hạng j đúng trong ô đó. Vì thế mọi cách trả lời chính xác mọi truy vấn kiểu này phải giữ đủ thông tin để khôi phục các số đếm đó. Đây là điều kiện về thông tin với lớp chính sách nêu trên, chưa phải chứng minh tối ưu số byte cho mọi kiến trúc.

### Nếu expert mới là LoRA sinh tự do

Cho phép một lựa chọn bổ sung là dùng đầu ra của LoRA mới. Trên dữ liệu mới có thể đo chất lượng của lựa chọn này bằng một tập riêng sau khi fit LoRA. Trên dữ liệu cũ, tính chi phí bằng toàn bộ số câu đúng có thể mất trong ô đó. Đây là cận trên bảo thủ. Nếu một LoRA chưa từng được đánh giá trên cohort cũ đang là expert phục vụ ở bước sau, số câu nó trả lời đúng cũng chưa biết. Lúc đó cần dùng cận theo tổng số câu trong ô hoặc chuyển sang mốc gốc lúc đăng ký từng task và báo rõ chỉ số đã thay đổi.

Chỉ cho phép hai lựa chọn là giữ kết quả cũ hoặc gọi LoRA mới thì cơ chế này là một gate. Không thể dùng kết quả của nó làm bằng chứng cho việc bản thân LoRA chịu lỗi routing tốt hơn. Nếu giữ nguyên yêu cầu mỗi expert là một LoRA sinh tự do duy nhất, thí nghiệm ở mục 5 là bước đầu hợp lý hơn.

## 3. Novelty có thể bảo vệ tới đâu?

- [Positive-Congruent Training](https://arxiv.org/abs/2011.09161) đã nghiên cứu lỗi đúng→sai khi cập nhật mô hình. [On Token’s Dilemma](https://arxiv.org/abs/2603.27481) đã xử lý việc thêm expert làm lệch định tuyến trong continual learning.
- [LLM-Blender](https://arxiv.org/abs/2306.02561) đã học xếp hạng câu trả lời. [Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html) cho thấy bài toán bảo vệ chính sách cũ khi học từ lịch sử đã có tiền lệ, với giả định khác.
- Bảng đếm, quy hoạch động và lựa chọn ứng viên đều quen thuộc. Giả thuyết hẹp đáng thử là thiết kế chung đơn vị quyết định của router, expert và thống kê lưu trữ để đánh giá **một expert chưa tồn tại khi dữ liệu bị xóa**, trên **đúng phần đã chuyển giao** qua nhiều lần mở rộng. Chưa có cơ sở tuyên bố là công trình đầu tiên.
- Reviewer có thể hỏi tại sao không gộp cả hệ thống thành một bảng (r,b) → j. Khi chỉ quan tâm phiên bản đang phục vụ, hoàn toàn có thể biên dịch thành bảng đó. Cần đo lợi ích học chung giữa các ô cùng b, độ ổn định khi chỉ thêm expert, khả năng tổng quát và chi phí so với học một bảng chung. Nếu không có lợi thế, nên thu hẹp đóng góp thành kết quả về đánh giá hoặc dừng hướng này.

## 4. Kiểm tra đã chạy

Bốn cặp Yelp/Amazon, BoolQ/MultiRC, IMDb/SST2, MNLI/CB, hai chiều, năm seed, tổng 40 lượt ghép. Mỗi lượt có hai task. Chỉ đọc train.json, chia phân tầng 60/20/20 cho fit, hiệu chỉnh và kiểm tra độc lập theo chỉ số dòng. Chưa loại trùng ngữ nghĩa giữa các phần. Các seed tái sử dụng dữ liệu. Đây là kiểm tra thăm dò, không phải 40 thí nghiệm độc lập hay kết quả T5. Biểu diễn băm 256 chiều, ridge, router dùng nhóm độ dài để có lỗi chuyển vùng. Nhóm độ dài chỉ phục vụ phép thử. Ở bước 1, bộ phân loại task đầu được đóng băng và cung cấp thứ tự tất cả nhãn. Expert đầu chọn hạng 1.

### Hai kiểm tra trước khi chọn cách đếm

[Độ lệch đầu ra](pilot.py) được khôi phục từ Gram của đặc trưng cũ. [Sai số bình phương với nhãn đúng](target.py) dùng thêm tích chéo đặc trưng và nhãn. Sai khác số học lớn nhất so với tính lại trực tiếp dưới 10⁻¹⁵ cho cả hai. Ở 34 lượt có cả mẫu cũ được thống kê và mẫu đúng bị đổi expert trong phần kiểm tra, tương quan hạng Spearman giữa các chỉ báo và tỷ lệ lỗi trên nhóm này khi chưa regularize lần lượt là 0,036 và 0,343. Các task khác số lớp, một số lượt có rất ít mẫu. Đây chỉ là mô tả. Tính một surrogate chính xác vẫn có thể dự báo rất kém.

Ở cùng hệ số 1, khớp đầu ra trên vùng chuyển có 3,51% đúng→sai và 50,50% accuracy mới. Khớp toàn bộ có 3,00% và 50,16%. Cần so ở cùng mức accuracy trên task mới trước khi kết luận. [RegMean](https://arxiv.org/abs/2212.09849) và [ACIL](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4b74a42fc81fc7ee252f6bcb6e26c8be-Abstract.html) là tiền lệ liên quan cho hướng dùng thống kê bậc hai.

### Đếm tổn hại và tính ngân sách

[Thử nghiệm chính](policy.py) xác nhận số đếm khớp trực tiếp trên phần hiệu chỉnh lịch sử ở 520 cấu hình, gồm các đối chứng và các ngân sách lặp lại trên cùng lượt. 50 ca tổng hợp kiểm tra bảng với hạng cũ thay đổi theo ô và so thuật toán với vét cạn. Dữ liệu cũ chỉ được mở lại ở bước audit của chương trình để kiểm tra đáp án. Bảng dưới là trung bình đều 40 lượt trên phần độc lập, đơn vị %.

| Phương pháp | Đúng→sai cũ ↓ | Accuracy cũ ↑ | Accuracy mới ↑ |
|---|---:|---:|---:|
| Head tuyến tính mới học tự do | 4,64 | 50,94 | 50,94 |
| Chọn hạng chỉ theo task mới | 4,05 | 50,56 | 47,78 |
| Bảng chung, ngân sách 1% | 0,44 | 51,63 | 44,55 |
| Giả sử r và b độc lập, ngân sách 1% | 0,31 | 51,74 | 44,32 |
| Bảng chung, ngân sách 5% | 1,76 | 51,22 | 46,05 |

Ngân sách 1% được giữ trên phần lịch sử ở cả 40 lượt dùng bảng chung. Phần kiểm tra độc lập có **8/40 lượt vượt 1%**. Ở ngân sách 0, vẫn có 7/40 lượt phát sinh lỗi ngoài mẫu. Cách đếm có lợi thế tính đúng trên lịch sử. Chưa thấy ưu thế rõ trên dữ liệu độc lập. Riêng việc giới hạn expert chọn hạng đã mất 3,16 điểm accuracy mới so với head tự do ở phiên bản chỉ học task mới.

[Kiểm tra thêm với lựa chọn tự do](free_action.py) dùng phần 20% hiện tại để chọn hành động cho cả ba đối chứng sau khi đã fit head tự do trên 60%. Tại ngân sách 1%, gate hai lựa chọn đạt 45,17% accuracy mới và 0,30% đúng→sai cũ. Cho chọn cả các hạng và head tự do đạt 45,55% và 0,46%. Cận lịch sử đúng trong 720 cấu hình kiểm tra. Đây là mô hình tuyến tính thay thế cho việc thử LoRA. Hai bảng dùng dữ liệu học chính sách khác nhau nên chỉ so sánh trực tiếp trong cùng thí nghiệm.

### Nếu được dùng lại đúng các câu hỏi cũ thì sao?

[Nhánh chẩn đoán có replay](oracle.py) cho head tuyến tính học trực tiếp trên các câu cũ từng đúng. Ba cách lấy cùng số mẫu trong mỗi lượt, trung vị 35 câu. Mỗi nhánh dùng hệ số lớn nhất trong lưới thử mà accuracy sau routing trên phần hiệu chỉnh của task mới giảm tối đa 1 điểm phần trăm so với baseline. Việc chọn hệ số không dùng tập kiểm tra. Đây là quy tắc thăm dò, chưa cân bằng hoàn toàn accuracy mới trên phần độc lập.

| Mẫu cũ cho expert mới học | Đúng→sai cũ ↓ | Accuracy cũ ↑ | Accuracy mới ↑ |
|---|---:|---:|---:|
| Không dùng | 4,637 | 50,940 | 50,940 |
| Đúng vùng sắp chuyển | 3,749 | 51,349 | 50,091 |
| Ngẫu nhiên từ mọi vùng | 3,761 | 51,246 | 50,180 |
| Vùng giữ nguyên | 4,001 | 51,192 | 49,964 |

Đúng vùng và ngẫu nhiên chỉ cách 0,012 điểm phần trăm đúng→sai, trong khi ngẫu nhiên giữ hơn 0,089 điểm accuracy mới. Đối chứng ngẫu nhiên có thể lấy trúng câu trong vùng chuyển. Đây là kiểm tra lợi ích của việc biết chính xác vùng đó khi có cùng ngân sách dữ liệu. Không có lý do từ phép thử này để ưu tiên huấn luyện chọn lọc. Cũng chưa thể loại trừ hiệu ứng với biểu diễn ngữ nghĩa và LoRA thật.

## 5. Quyết định tiếp theo cho SigRoute

1. **Đo dư địa trước.** Trên train giữ riêng, dựng tình huống task gần nhau, đổi cách diễn đạt chỉ dẫn mà vẫn xác định được nhiệm vụ. Với router mạnh, đếm số câu cũ ban đầu đúng thực sự mất khi chuyển sang expert mới. Tính cả theo task. Nếu chỉ có 0,2% câu mất thì sửa tất cả số này cũng chỉ đóng góp tối đa 0,2 điểm trên cùng mẫu số.
2. **Đo trần cho LoRA thật.** Giữ nguyên router. Trong một nhánh chẩn đoán cho phép replay, huấn luyện LoRA mới với đúng mẫu cũ từng đúng mà nó sẽ nhận. So với cùng số mẫu cũ chọn ngẫu nhiên, cùng số mẫu ở vùng không chuyển, và chỉ học task mới. Giữ riêng dữ liệu đánh giá. Đây là đối chứng đặc quyền để kiểm tra cơ chế, không thuộc phương pháp không replay và không phải cận trên toán học.
3. **Bác bỏ cơ chế nếu cần.** Nếu ngay cả với dữ liệu thật, chọn đúng vùng không cải thiện đường đánh đổi giữa số lỗi cũ và điểm mới, dừng. Nếu có lợi thế, kiểm tra phương pháp đếm trên cùng router cố định, cùng tập ứng viên, cùng ngân sách bộ nhớ. Đảo vùng chuyển A và B trong một thí nghiệm kiểm soát. Lợi ích của việc bảo vệ A phải mạnh hơn khi router thật sự gửi A sang.
4. **Nếu muốn tuyên bố kiểm soát rủi ro ngoài mẫu**, tách riêng bảng audit không dùng để chọn chính sách. Báo khoảng tin cậy cho chính sách cố định và mức vượt ngân sách qua các lần mở rộng. Thống kê ô thưa có thể tiết lộ thông tin cá nhân. Không có bảo đảm riêng tư. Nếu bỏ các ô thưa, báo tỷ lệ bao phủ và tính toàn bộ số câu có thể mất của phần thiếu vào cận.

## Chạy lại

Từ thư mục sepia với Python, NumPy, SciPy và scikit-learn. Các lệnh chỉ ghi CSV cạnh script.

```sh
python3 output/direction_a/pilot.py
python3 output/direction_a/target.py
python3 output/direction_a/policy.py
python3 output/direction_a/free_action.py
python3 output/direction_a/oracle.py
```

Kết quả chi tiết có trong [pilot_results.csv](pilot_results.csv), [target_results.csv](target_results.csv), [policy_results.csv](policy_results.csv) [free_results.csv](free_results.csv) và [oracle_results.csv](oracle_results.csv). Các nhận xét về review có trong [bản đối chiếu](../sigroute/doc-va-doi-chieu.md) và [phản hồi về bất đối xứng](../../submission/sigroute_openreview_reviews.md#L328).

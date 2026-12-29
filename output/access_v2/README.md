# Khi nào nên để ngữ cảnh thay đổi expert?

Đây là nghiên cứu thăm dò nối tiếp [access_v1](../access_v1/README.md). Trọng tâm là đường truy cập tới expert cũ khi danh sách ứng viên lớn lên. Chưa có thí nghiệm chất lượng câu trả lời hay forward transfer. Kết luận quan trọng là **học cách phối hợp hai cách đọc cho accuracy tốt hơn local pooling, nhưng chưa chứng minh giảm được cạnh tranh so với phối hợp đều**.

## Sửa cách hiểu tập đánh giá

Dùng lại đúng 24 intent của [SGD](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue), 46 support/intent/lần lấy mẫu và 48 test/intent. Kiểm tra lại tất cả frame theo đúng cặp split và dialogue ID trong [audit.py](audit.py). ID số của dialogue có thể trùng giữa các split. Bản v1 chỉ cập nhật lịch sử intent khi một lượt có đúng một active intent khác NONE. Do đó “prior” là intent đơn hợp lệ gần nhất theo bộ lọc, có thể cách nhiều lượt. Không được gọi cả 1.152 mẫu là chuyển hẳn sang ý định mới.

- 599 mẫu chưa thấy nhãn đích trong bất kỳ frame USER trước đó.
- 553 mẫu đã thấy nhãn đích ngay ở lượt USER trước, cùng các frame khác. Nhãn này không được đưa vào router. Trong 2.208 phần tử pool support có 859 mẫu thuộc nhóm sau.
- Hai nhóm có phân bố intent khác nhau. Đây là phân tích dị biệt quan sát, không chứng minh intent xuất hiện trước là nguyên nhân gây ra mọi chênh lệch. Xem [audit.csv](audit.csv), [effects.csv](effects.csv) có cả macro accuracy.
- V1 dùng lịch sử dài hơn. Ghép riêng embedding câu hỏi và cặp lượt trước trong cùng forward, giữ nguyên ridge không intercept và penalty 1, thay đổi accuracy MiniLM lần đầu −1,00 điểm, đã thấy +19,93. T5 lần đầu +1,20, đã thấy +19,96. Tỷ lệ bị chọn về prior với local Mahalanobis T5 chỉ là 1,94% trên tổng mẫu × seed. Việc hạ điểm prior vô điều kiện khó giải quyết phần lỗi còn lại.

## Phương pháp đã chạy

Một lần chạy encoder đóng băng trên câu hiện tại nối với lượt USER trước và phản hồi SYSTEM ngay sau nó. Giữ thứ tự query trước như v1. Cách cắt này là lựa chọn baseline sau khi xem dữ liệu, có thể mất thông tin từ xa. Chỉ router dùng cửa sổ ngắn. Kịch bản sử dụng thật có thể cho expert đọc lịch sử đầy đủ nhưng điều này chưa được đo. Chưa thử encoder chỉ nhìn về quá khứ.

1. Lấy ba trung bình token rồi chuẩn hóa riêng. A là vị trí câu hiện tại đã contextualize, B là cặp USER–SYSTEM trước, C là toàn cửa sổ kể cả token đặc biệt. A đã có thể mang thông tin B.
2. Dùng hai bộ ridge đa lớp trên A và C. Khi intent mới đến, cộng thống kê vào từng bộ. Với mỗi mẫu mới, loại đóng góp chính nó bằng công thức leave-one-out ridge để nhận hai dự đoán. Không chạy lại encoder.
3. Khi đúng một dự đoán đúng, nhãn học bằng 1 nếu C thắng, bằng 0 nếu A thắng. Các ca cả hai đúng hoặc cùng sai không xác định cách đọc nào tốt hơn. Không có dữ liệu đủ điều kiện thì dùng 0,5. Tỷ lệ trung bình tích lũy là đối chứng rate.
4. Học ridge một đầu ra với intercept, penalty 1 trên [A,B] chia căn hai. Cập nhật moment gộp sau mỗi intent. Dự đoán trọng số w, cắt vào [0,1]. Chọn expert có điểm (1−w)A_score + w C_score cao nhất. Đây là trọng số hồi quy, không mặc định là xác suất đã hiệu chỉnh. Không có ngưỡng confidence, nhãn lịch sử hay forward qua từng LoRA.

[online.py](online.py) là implementation dùng moment. Trạng thái O(d² + Kd) gồm hai ma trận Gram, các cột theo intent, moment cho hồi quy gate. Ở d=1024, riêng ba ma trận vuông float64 khoảng 48 MiB. Chưa tối ưu phép giải hệ khi thêm task. Phiên bản này refit các cột cũ từ thống kê, vì vậy điểm cũ có thể dịch chuyển. Không lưu ví dụ trong router. Phần đánh giá có cache để tái lập, kiểm tra độc lập và chạy đối chứng. Không suy ra bảo đảm riêng tư từ moment.

## Kết quả chạy từng intent một

Năm seed support × năm thứ tự, 24 bước. Cùng 1.152 ví dụ, 1.014 hội thoại. Mỗi hàng so cùng encoder, cùng cửa sổ và cùng penalty. Fixed là trung bình đều **điểm** hai bộ ridge. Rate là một trọng số chung tính trên các ca cả hai bất đồng với đúng một bên đúng. Khoảng 95% resample 5.000 lần theo dialogue sau khi lấy trung bình dự đoán đúng/sai qua các lần chạy. Không tính lại mô hình, không hiệu chỉnh thử nhiều phương án.

| Encoder | Penalty | Local | Window | Rate | Fixed | Online | Δ online − fixed [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| T5-Large | 1 | 75,89 | 84,41 | 87,97 | 87,52 | 89,61 | +2,10 [1,32, 2,91] |
| T5-Large | 0,1 | 77,17 | 87,47 | 90,02 | 90,36 | 91,12 | +0,76 [0,16, 1,37] |
| MiniLM | 1 | 87,34 | 88,21 | 89,92 | 89,98 | 90,12 | +0,14 [−0,11, 0,38] |
| MiniLM | 0,1 | 86,22 | 88,70 | 89,86 | 89,88 | 89,89 | +0,01 [−0,33, 0,33] |

T5 penalty 0,1 sửa 2,05 và làm hỏng 1,29 điểm so với fixed. Trên nhóm chưa thấy intent, online 90,66 thấp hơn fixed 91,22. Trên nhóm đã thấy, online 91,62 cao hơn fixed 89,44. Dùng một mức penalty cố định không bảo đảm tối ưu cho hai cách đọc có phân phối khác nhau. Đây là pilot đã xem test nhiều lần. Đọc [t5_final.csv](t5_final.csv) và [mini_final.csv](mini_final.csv) để thấy đủ các số.

## Cạnh tranh khi thêm expert

Đánh giá cùng truy vấn thuộc tám intent ban đầu. old8 dùng mô hình khi đã học tám intent. held8 dùng mô hình cuối với chỉ tám ứng viên đó được phép thắng. old24 giữ nguyên toàn bộ điểm cuối và cho phép 24 intent thắng. displaced = held8 − old24 đo hiệu ứng thêm 16 ứng viên tại **điểm cuối cố định**. Không tương đương thêm từng expert ngoài đời hay phép so tiền nhiệm cùng cặp của v1.

| Encoder, penalty | old8 fixed → online | old24 fixed → online | displaced fixed → online | 16 intent sau fixed → online |
|---|---:|---:|---:|---:|
| T5, 1 | 95,67 → 96,09 | 88,78 → 90,09 | 7,17 → 6,67 | 86,89 → 89,38 |
| T5, 0,1 | 96,62 → 96,85 | 91,50 → 91,65 | 5,00 → 5,35 | 89,80 → 90,86 |
| MiniLM, 1 | 96,60 → 96,35 | 88,88 → 89,00 | 7,19 → 7,10 | 90,54 → 90,68 |
| MiniLM, 0,1 | 96,27 → 96,22 | 89,36 → 89,25 | 6,29 → 6,43 | 90,14 → 90,20 |

Ở T5 penalty 0,1, gain ròng đến chủ yếu từ nhóm 16 intent sau. Cùng cấu hình, [t5_shrink.csv](t5_shrink.csv) cho thấy trên số mẫu cũ, 19,80% bị thu hẹp khoảng trọng số cho phép thắng khi thêm 16 đối thủ, 3,07% từ có nghiệm thành vô nghiệm, 2,60% mất ở trọng số 0,5 nhưng vẫn còn một trọng số khác cứu được. Con số cuối là dư địa cục bộ với điểm giữ cố định. Không phải gain đạt được. Khi một đối thủ đã hơn nhãn thật ở cả hai cách đọc thì mọi phối hợp lồi đều thua. Nhiều đối thủ cũng có thể đặt ra các yêu cầu mâu thuẫn.

## Hướng đề xuất và các thử nghiệm âm

Xem [method.md](method.md) và [pivot.csv](pivot.csv) về thử nghiệm loại đối thủ và kết quả âm. [design.md](design.md) ghi thứ tự các pilot sau khi thấy kết quả trước. [pilot.csv](pilot.csv) so cách chia lượt. [policies.csv](policies.csv) so hai gate margin trên lịch sử dài. [comparison.csv](comparison.csv) và [refined.csv](refined.csv) dùng ba block tám intent, khác với triển khai cuối. Các phương án gồm chọn cứng theo gain top-1, nghịch đảo hạng, gate huấn luyện bằng metadata, midpoint của khoảng khả thi, và dự đoán mềm từ các bất đồng. [curve.csv](curve.csv) là sensitivity trên test, không chọn trọng số triển khai. Không có bằng chứng midpoint hay nghịch đảo hạng tạo ra ưu thế ổn định. Tên need_more/need_less trong *_bounds.csv chỉ việc một đầu mút sai còn đầu kia đúng, không hàm ý 0,5 đang sai.

## Tái lập

Dùng môi trường và cache SGD sau [run.sh của v1](../access_v1/run.sh) trên Apple Silicon. Giữ hai thư mục cạnh nhau. Chạy từ gốc dự án.

    bash output/access_v2/run.sh
    bash output/access_v2/run.sh cached
    bash output/access_v2/run.sh verify

Dòng đầu chạy toàn bộ v2. Dòng thứ hai bỏ qua hai lần trích đặc trưng nếu đã có cache mới. Dòng cuối dựng độc lập mục tiêu gate bằng dạng đối ngẫu trên cache, kiểm tra số bất đồng, tỷ lệ và dự đoán cuối của cả năm chính sách trong 100 cấu hình. [sequence.py](sequence.py) chạy router thật. [measure.py](measure.py) chỉ đánh giá và kiểm tra. Tất cả tiền xử lý, mã và kết quả cần tách khỏi môi trường huấn luyện khi dùng mô hình thật.

# Nhận diện task trong hệ cô lập tham số

[Diễn biến theo bước](steps.csv) · [Từng truy vấn](trajectory.csv) · [Tổng hợp](summary.csv) · [Can thiệp khi thêm Yahoo](yahoo.csv) · [Hai đối chứng khoảng cách](simple.csv)

## Phát biểu cần kiểm tra

Khi có đủ bằng chứng để phân biệt hai yêu cầu, liệu router có dùng được bằng chứng ấy một cách ổn định sau khi thêm task cạnh tranh? Phải tách việc nhận ra nguồn dữ liệu, xác định yêu cầu và đưa đến một expert có thể trả lời đúng. Trong O4 gốc, nhãn ID là nguồn dữ liệu. Nếu hai nguồn dùng cùng quy tắc gán nhãn, đổi nguồn có thể không thay đổi đáp án. Khi hai yêu cầu đòi hai kết quả khác nhau mà đầu vào hoàn toàn trùng nhau, thiếu thông tin để nhận diện. Cần loại trường hợp đó khỏi phép thử về chất lượng biểu diễn.

### Vì sao đúng trên benchmark chưa phân biệt được các cơ chế?

Ví dụ lý tưởng hóa có hai task. Một vector có hai tọa độ (aD, bT) với D chỉ miền, T chỉ yêu cầu, cả hai nhận giá trị ±1, a và b dương. Train và test gốc luôn D = T. Cả đọc dấu tọa độ đầu và đọc dấu tọa độ sau đều đạt 100%. Bộ chọn tâm gần nhất dùng tích vô hướng với (a, b). Khi D = −T, nó dự đoán theo miền nếu a > b, theo yêu cầu nếu a < b. Cùng một embedding vẫn chứa trọn thông tin T. Với Mahalanobis cố định, có thể xét ví dụ trong hệ tọa độ đã làm trắng. Đây là phản ví dụ về tính không duy nhất của lời giải, không phải mô tả đã xác thực của T5.

Muốn kết luận rằng mô hình dùng tín hiệu bề mặt, phải độc lập thay đổi tín hiệu đó trong khi giữ đúng yêu cầu và đo quyết định. Muốn kết luận pooling có vấn đề, phải so các cách đọc trên cùng dữ liệu, cùng mức giám sát và những khung chưa gặp. Muốn kết luận có quên, phải giữ nguyên từng truy vấn qua thời gian.

## Thăm dò trên O4

Dùng lại [giao thức và dữ liệu](../acl_revision/probe/protocol.md) cùng [các mẫu câu](../gap_audit/design.py). T5-Large đóng băng, trung bình token tầng cuối. Mahalanobis một tâm mỗi task, covariance chung OAS từ phần dư sau khi trừ tâm từng task. Tại bước t chỉ sử dụng tâm và tổng tích ngoài tích lũy đến t, không fit bằng mẫu test hay dùng đặc trưng task tương lai. Script đọc cache toàn bộ để mô phỏng ngoại tuyến. Mỗi task 128 câu train và 48 câu đánh giá. Không huấn luyện lại expert.

| Fit → đánh giá | N | Sai ID khi vừa thêm task tương ứng | Đúng lúc đầu, từng sai về sau | Đúng lúc đầu, sai ở cuối | Sai lúc đầu, đúng ở cuối | Sai ID cuối |
|---|---:|---:|---:|---:|---:|---:|
| Gốc → gốc | 720 | 0 | 0 | 0 | 0 | 0 |
| Gốc → A | 288 | 0 | 27 | 9 | 0 | 9 |
| Gốc → B | 288 | 0 | 28 | 24 | 0 | 24 |
| Gốc → chỉ dẫn chung từng cặp | 288 | 1 | 38 | 31 | 1 | 31 |
| Gốc và A → B | 288 | 0 | 2 | 0 | 0 | 0 |
| Bỏ Definition cả hai phía | 720 | 9 | 18 | 10 | 2 | 17 |

Các phiên bản A, B và chỉ dẫn chung tập trung vào sáu task MNLI/CB, IMDb/SST-2 và Amazon/Yelp. Giữ nguyên thân và ID dataset. Khung viết lại có thể thay đổi độ cụ thể, chưa được thẩm định về tương đương. Chỉ thay prompt router. Expert luôn nhận prompt gốc. Bước đầu của MNLI có duy nhất một ứng viên. Không dùng riêng số đo lúc mới thêm làm bằng chứng router đã học tốt. Với B, sau bước 11 cả 288 câu đều thuộc các task đã vào hệ. Số sai lần lượt là 12, 10, 11, 15, 24 từ bước 11 đến 15.

### Tách hai nguyên nhân khi thêm Yahoo ở bước 15

Cố định 288 truy vấn B, các tâm cũ và biểu diễn từng câu. Thay độc lập covariance dùng để tính khoảng cách và danh sách ứng viên.

| Covariance | 14 ứng viên | 15 ứng viên |
|---|---:|---:|
| Trước Yahoo | 15 lỗi | 15 lỗi |
| Sau Yahoo | 24 lỗi | 24 lỗi |

Không câu nào chọn Yahoo. Chín thay đổi là bảy MNLI → RTE, một MNLI → CB, một SST-2 → IMDb. Hai câu đúng thành sai về đáp án, bảy không đổi về tính đúng. Với cùng covariance, thêm ứng viên không làm thay đổi quyết định nào ở bước này. Thay đổi do ước lượng lại metric gồm cả shrinkage. Đây là can thiệp hậu nghiệm trên đúng một chuyển tiếp. Không khẳng định giữ nguyên covariance cũ là tối ưu cho Yahoo. Các cột new_wins và old_wins trong steps.csv chỉ cho biết nhánh thắng khi một ID đúng thành sai, chưa đủ suy ra nguyên nhân cho những bước khác.

### Ba đối chứng chống diễn giải quá mức

1. Nếu cho phép tra đáp án ID phổ biến nhất trên chính test với mỗi độ dài token đầy đủ, mức trần trên mẫu là 401/720. Chỉ đếm token không thể giải thích 720/720. Điều này không loại ảnh hưởng kết hợp của độ dài với tín hiệu khác.
2. [Cùng embedding, khung B](../acl_revision/probe/summary.csv), Mahalanobis một tâm sai 24 ID, năm tâm sai 7, khoảng cách tới không gian con hạng 32 sai 4. So với ép đúng expert, lần lượt mất ròng 3, 0 và −1 câu đúng. Thêm A khi fit một tâm xóa cả 24 lỗi cuối. Do đó phép thử B chưa chứng minh cần đổi biểu diễn. Đây là các biến thể cục bộ, không phải bản tái lập EPI hay GeoRoute nguyên bản.
3. [Cặp yêu cầu khác nhau](../request_routing/results.md) gợi ý tín hiệu ở cấp token đáng kiểm tra. Đây là mục tiêu phân loại mới và có điều kiện được cấp vị trí cụm từ. Không trộn điểm vào O4.

## Quy tắc ra quyết định

- Giữ chuẩn mạnh gồm Mahalanobis, không gian con theo task và tăng đa dạng mẫu câu. Chấm cả ID và số đáp án đúng bị mất trừ số được sửa.
- Nếu thêm task chỉ gây đổi thứ hạng giữa các nhánh cũ, kiểm tra trước việc cập nhật metric. Nếu ứng viên mới thắng, kiểm tra cạnh tranh trực tiếp ở cùng metric.
- Khi đã loại nguyên nhân cập nhật, kiểm tra pooled vector với nhiều bộ đọc và so với trạng thái từng token cùng encoder, cùng ánh xạ giám sát. Kiểm tra đồng thời biến thể giữ nguyên yêu cầu và cặp thay đổi yêu cầu với nội dung, bộ nhãn và độ dài được đối sánh. Dùng khung và miền giữ riêng. Tách chẩn đoán cần biết vị trí cụm từ khỏi phương pháp thực sự triển khai được.
- Chỉ phát triển phương pháp mới nếu lợi ích còn khi so với cách đơn giản, lặp lại ở task khác và cải thiện đầu ra của hệ. Chưa xác lập được điều này trên O4.

## Giới hạn và tái lập

Đánh giá hậu nghiệm trên mẫu đã khảo sát. Seed 7 cho kho LoRA lịch sử. Phiên bản dev/test cục bộ bị trùng, chưa xác định được dữ liệu dev lúc chọn checkpoint. Điều này ảnh hưởng diễn giải EM của expert. Phần ID của router chỉ dùng đặc trưng T5 gốc. Mỗi phiên bản của cùng một câu được giữ nguyên qua thời gian. Không đếm các phiên bản hay bước như mẫu độc lập.

Dùng môi trường hiện có của [probe O4](../acl_revision/README.md), cache acl/probe.npz và các CSV đã lưu. Từ thư mục sepia chạy

```sh
export AGWORK="$HOME/Library/Caches/sepia-ag128"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$AGWORK/venv/bin/python" output/identification/audit.py
"$AGWORK/venv/bin/python" output/identification/controls.py
```

Đã đối chiếu dự đoán bước cuối với toàn bộ các dòng tương ứng trong detail.csv và kiểm tra covariance tích lũy với sklearn. Script thứ hai kiểm tra lại các dự đoán ở cả hai bước 14 và 15.

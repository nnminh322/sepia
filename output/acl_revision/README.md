# Router nhận ra bộ dữ liệu hay yêu cầu của người dùng?

[Phương án sửa từng phần cho ACL](revision.md) · [Đọc MSA và đối chiếu prior work](reading.md) · [Kết quả theo task](probe/summary.csv) · [Thay đổi yêu cầu](probe/contract_summary.csv) · [Hồ sơ hướng nghiên cứu khác](../future_paper/README.md)

**Giữ embedding làm đầu vào của phép thử. Xem lại việc dùng độ giống với một dataset để quyết định expert nào phải trả lời.** Trong 720 câu O4 tiêu chuẩn, có thể bỏ instruction ở cả train và test của router rồi vẫn nhận ra nguồn của 97,64% câu. Nhưng khi cùng một review cần hai loại câu trả lời, chính router đạt 100% ID ở phép thử chuẩn chỉ chọn đúng họ expert 53,39% lượt. Câu hỏi quan trọng là thông tin nào trong embedding chi phối quyết định.

## 1. Instruction có giải thích toàn bộ kết quả không?

T5-Large, 15 LoRA lịch sử O4 seed 7. Fit mỗi chữ ký trên 128 câu/task, **expert không bị giới hạn ở 128 câu**. Giữ prompt đưa cho expert cố định ở bản gốc. Mỗi ô là **số sai task ID / số đúng EM** trong 720 câu, 48 mỗi task. Nếu ép dùng đúng expert thì có 605 câu đúng. Thay đổi nguồn ở bảng chỉ áp dụng cho router. [Thiết kế](probe/protocol.md) · [Điểm từng dòng](probe/detail.csv).

| Đầu vào khi fit → khi chấm | T5 một tâm | T5 năm tâm | SigRoute K=5 r=8 | Lookup một tâm |
|---|---:|---:|---:|---:|
| Đầy đủ → đầy đủ | 0 / 605 | 0 / 605 | 10 / 599 | 9 / 600 |
| Đầy đủ → bỏ instruction | 119 / 555 | 97 / 564 | 260 / 428 | 313 / 408 |
| Bỏ instruction → bỏ instruction | 17 / 601 | 20 / 598 | 48 / 583 | 92 / 556 |
| Bỏ thêm tên trường ở cả hai phía | 33 / 585 | 45 / 573 | 123 / 523 | 218 / 450 |

T5 dùng trung bình trạng thái cuối của encoder đóng băng, lookup dùng trung bình embedding token trước encoder. Các đối chứng một và năm tâm dùng Mahalanobis, covariance chung với OAS. Một tâm cho phép tính trước ma trận tuyến tính. Phương án subspace hạng 32 trên cùng feature T5 sai 0 câu ở mẫu gốc và 80 câu khi bỏ instruction chỉ phía chấm. Đây là kiểm tra quy tắc, khác cấu hình GeoRoute gốc.

- Tra dòng đầu bằng bảng dựng từ train nhận diện đúng 70.861/70.861 dòng Long và 1.197/1.197 dòng SuperNI cục bộ, với COPA nhận phần không khớp ở Long. [Mã kiểm tra](../sigroute/check_prompts.py). Benchmark có một cách giải tắt hoàn hảo. Điều đó chưa chứng minh một router cụ thể chỉ dùng dòng đầu.
- Số lỗi một tâm từ 0 lên 119 khi cắt instruction ở phía test và giảm còn 17 khi fit lại. Trong 17 lần chọn nhầm, chỉ năm lần mất đáp án đúng và một lần sửa được. Nhận diện nguồn vẫn có thể dựa vào chủ đề, cấu trúc, độ dài hoặc văn phong. COPA còn chứa yêu cầu trong thân câu. Tên trường chỉ được loại theo danh sách mẫu, không khử hết tín hiệu. Mức 95,42% sau khi gỡ tên trường không chứng minh hiểu task.
- Đổi chéo instruction theo từng cặp MNLI/CB, IMDb/SST-2, Amazon/Yelp, giữ nguyên nội dung, Mahalanobis một tâm đổi expert 136/288 lần. Cả 136 chuyển đúng sang nguồn của instruction được hoán đổi. Mất 24 câu đúng, sửa được năm. Đây là can thiệp gây xung đột có chủ ý. Với cách diễn đạt B, router này đổi 24 lần và chỉ mất ba câu đúng. SigRoute đổi 32 lần, mất 23 và sửa một. [Bảng chuyển đổi so với chính router ở prompt gốc](probe/paired.csv).
- Thêm cách viết A vào train cho sáu task giúp một tâm giảm lỗi trên B từ 24 xuống 0, nhưng vẫn còn 23 lỗi trên mẫu chung. SigRoute giảm từ 36 xuống 13 trên B, đồng thời tăng lỗi từ 10 lên 15 trên 720 câu gốc. Chưa có lý do coi thêm paraphrase là giải pháp chung. [Điều chỉnh triển khai khi lặp dữ liệu gây lỗi PPCA](probe/additions.md).

## 2. Khi instruction thay đổi điều cần trả lời

Giữ 96 review nguyên văn, 48 Amazon, 48 Yelp, cân bằng bốn mức ngoài neutral. Mỗi review có hai yêu cầu, mỗi yêu cầu có hai cách viết A và B. Câu hỏi liệt kê rõ năm nhãn sentiment hoặc Good/Bad. Cả router và expert nhận yêu cầu thực tế. Nhãn hai mức là phép gộp xác định trước theo cực tính. Có 384 lượt trên 96 review. Không có ID duy nhất, IMDb và SST-2 cùng chấp nhận Good/Bad, Amazon và Yelp cùng chấp nhận năm mức. Chấm greedy EM, không ràng buộc logits. [Thiết kế](probe/contract.md) · [Đáp án](probe/contract_detail.csv).

| Chọn expert | Đúng bộ nhãn trên 384 | EM trên 384 | Cùng review đúng cả hai yêu cầu trên 192 cặp |
|---|---:|---:|---:|
| Mahalanobis chỉ đọc thân bài | 192 | 138 (35,94%) | 0 |
| Lookup, Mahalanobis một tâm | 257 | 198 (51,56%) | 45 |
| T5, Mahalanobis một tâm | 205 | 151 (39,32%) | 10 |
| T5, Mahalanobis năm tâm | 197 | 141 (36,72%) | 2 |
| T5, subspace hạng 32 | 200 | 144 (37,50%) | 2 |
| T5, SigRoute | 202 | 147 (38,28%) | 8 |
| Đọc danh sách, chọn expert đến sớm nhất | 384 | 316 (82,29%) | 128 |
| Đọc danh sách, rồi Mahalanobis một tâm | 384 | 322 (83,85%) | 139 |
| Đọc danh sách, rồi SigRoute | 384 | 324 (84,38%) | 138 |

Hai cách viết của một review không độc lập. [Bảng cặp](probe/contract_pairs.csv). Khi yêu cầu đổi, SigRoute chuyển expert ở 34/192 cặp và chỉ chọn đúng họ expert cho cả hai bên ở 15/192 cặp. Với Good/Bad, chỉ 16/192 câu trả lời của SigRoute hợp lệ và 14/192 đúng. Trong 176 câu ngoài bộ nhãn có thêm 139 câu phản ánh đúng cực tính khi quy đổi thủ công nhãn năm mức sang Good/Bad. Để nguyên neutral và câu không ánh xạ được. [Chẩn đoán hậu nghiệm](probe/remap.csv). Không cộng 139 vào EM chính thức.

**Hiệu quả lớn đến từ thông tin về đầu ra ở phép thử này.** Chọn sớm nhất là IMDb cho hai mức, Yelp cho năm mức. Sau khi đọc danh sách, chọn tiếp bằng SigRoute hơn chọn sớm nhất 2,08 điểm, khoảng bootstrap 95% từ −2,08 đến +6,25. Tăng so với SigRoute không lọc là 46,09 điểm, khoảng từ +42,97 đến +48,96. Đã resample 20.000 lần theo review trong từng miền, giữ nguyên bốn biến thể cùng nhau. Đây là khoảng mô tả có điều kiện trên một bank, hai miền và hai mẫu câu. [Các hiệu](probe/contract_effects.csv).

Bộ lọc đọc danh sách sau dấu hai chấm trong các câu tự xây và đối chiếu tập nhãn train. Cả hai bộ nhãn rời nhau, nên kiểm tra này chủ đích làm lộ lỗi. Chỉ 6/15 Definition gốc Long có xuất hiện nguyên văn mọi nhãn, chưa kể khác biệt cú pháp. [Kiểm tra chuỗi](probe/literal.csv). Không lấy 84,38% làm AP mới hoặc bằng chứng phương pháp đã tổng quát cho câu lệnh tự do.

## 3. Vector có lưu thông tin mà router bỏ qua không?

Sau khi xem kết quả, tạo các cặp dùng cùng review train cho hai yêu cầu trên 16 câu Amazon và 16 Yelp. Tạo đúng hai tâm ứng với **yêu cầu** bằng mẫu A. Chọn tâm gần nhất cho từng truy vấn mẫu B ngoài train, rồi chọn expert sớm nhất hoặc dùng SigRoute trong nhóm suy ra. Không cung cấp ID hoặc danh sách tách sẵn lúc suy luận. Từ nhãn vẫn hiện trong văn bản. Đây là probe có thêm giám sát về yêu cầu, đã biết hai nhóm, không phải thử nghiệm CL online.

| Tín hiệu trên 192 lượt mẫu B | Đúng họ đầu ra | EM với expert sớm nhất | EM với SigRoute trong nhóm |
|---|---:|---:|---:|
| Đọc đúng danh sách tường minh | 192 | 162 | 163 |
| Hai tâm trên token lookup | 188 | 159 | 160 |
| Hai tâm trên embedding T5 | 174 | 147 | 148 |
| SigRoute gốc, không giới hạn nhóm | 97 | — | 71 |

Cùng encoder T5 vẫn cho phép đọc ra loại yêu cầu ở 90,63% lượt khi thay mục tiêu phân loại. Tỷ lệ tương ứng của lookup là 97,92%, có thể dựa vào trùng từ nhãn. Chưa có bằng chứng hiểu ngữ nghĩa khi đổi từ nhãn hoặc khi cùng bộ nhãn dùng cho hai phép toán khác nhau. [Thiết kế hậu nghiệm](probe/diagnostic.md) · [Kết quả theo miền](probe/diagnostic.csv) · [Sinh thật sau khi đoán nhóm](probe/diagnostic_decoded.csv).

## 4. Chi phí, phạm vi và cách chạy

- [Thời gian scoring](probe/time.csv) trên CPU Apple M4, batch 1, 8 lượt làm nóng và 96 lượt đo. Trên 15 task, SigRoute NumPy mất 14,57 ms trung vị và 17,09 ms p95, Mahalanobis tính trước ma trận mất khoảng 0,0034 và 0,0052 ms. Với 50/100 slot được sao chép từ 15 chữ ký, trung vị SigRoute là 49,78/92,66 ms. Đây là microbenchmark mã hiện tại, không gồm token hóa, encoder, LoRA, chuyển expert hay sinh. Không diễn giải thành mức tăng tốc toàn hệ thống hoặc kết quả 100 task thật.
- Dùng cùng tối đa 466 token thân bài ở router để tránh việc bỏ instruction vô tình cho xem thêm nội dung, có 27/720 lượt bị cắt. Không có token đầu vào trùng giữa train và test router ở ba điều kiện chính. Hai hàng MultiRC test trùng sau cắt, nên 720 hàng có 719 chuỗi phân biệt. Prompt của expert ở phép thử thứ nhất dùng cách cắt gốc. Dùng cache đáp án, sinh thêm 811 cặp còn thiếu và lặp 15 cặp để đối chiếu. Phép thứ hai sinh 848 cặp đầu vào và expert phân biệt. Chỉ số sử dụng EM, không dùng ROUGE.
- [Kiểm chứng split](probe/splits.csv) chưa đủ loại trừ việc chọn checkpoint trên test. 60/60 log O3/O4 seed 7/43 khôi phục best-dev. Phiên bản dữ liệu trên máy có dev và test giống nhau. Không có hash dev trên máy chạy lịch sử. Đây là bằng chứng thăm dò và lý do phải kiểm tra giao thức, không phải kết quả sạch để đưa thẳng vào bài.
- Từ thư mục sepia, dùng `bash output/acl_revision/probe/reproduce.sh report` để tổng hợp lại từ CSV. Bỏ `report` để chạy lại toàn bộ, hoặc dùng `cached` khi vẫn còn cache feature đúng chữ ký. Dùng môi trường Python 3.11 và [thư viện cũ](../ag128/requirements.txt), T5 ở AGWORK/t5, bộ O4 seed 7 ở SIG_ARCHIVE theo [thiết lập trước](../gap_audit/design.py). Script dùng lại code và dữ liệu thí nghiệm gốc trong output/gap_audit và output/o4_direct. Chạy lại đầy đủ sẽ ghi đè các bảng của probe này. Cảnh báo ROUGE của môi trường không tác động đến EM.

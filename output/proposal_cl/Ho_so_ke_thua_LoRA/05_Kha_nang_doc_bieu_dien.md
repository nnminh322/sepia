# 05 · Tri thức có sẵn và khả năng đọc biểu diễn

## 1. Cái gì có giá trị chuyển giao?

So cùng một lớp đầu ra trên ba mô hình cố định, cùng số mẫu, cách chọn L2 và fold. Hai nguồn có cùng input nhưng khác liên kết input–nhãn. Cột cuối là phần hơn nguồn xáo, không mặc định đó là lượng tri thức thuần túy.

| Đích | T5 gốc | Nguồn xáo | Nguồn thật | Thật − T5 | Thật − xáo |
|---|---:|---:|---:|---:|---:|
| Amazon | 35,29 | 35,94 | 59,64 | +24,35 | +23,70 |
| RTE | 77,34 | 69,92 | 83,33 | +5,99 | +13,41 |
| CB | 93,75 | 78,57 | 92,86 | −0,89 | +14,29 |
| Yelp | 24,09 | 51,95 | 60,29 | +36,20 | +8,33 |

Trên Amazon, RTE và Yelp, head trên nguồn thật vượt cả T5 lẫn nguồn xáo trong từng tổ hợp. Hai hàng CB và Yelp cho thấy lý do cần cả ba cột. Trên CB, xáo có thể làm hại những khả năng đã có. Trên Yelp, ngay nguồn xáo cũng giúp nhiều. Không thể quy toàn bộ phần tăng cho regularization, cũng không thể quy toàn bộ cho giám sát nguồn.

### Nếu chỉ cho phép một đường đọc

Linear chỉ dùng trạng thái h tại vị trí đầu decoder. Scores chỉ hiệu chỉnh vector điểm nhãn z. Residual dùng cả hai. Các head được học riêng trên cùng tập 128 câu và không chọn theo test.

| Cặp | Linear T5 | Linear xáo | Linear thật | Scores thật | Residual thật |
|:--|--:|--:|--:|--:|--:|
| Yelp → Amazon | 21,74 | 34,51 | 55,34 | 56,77 | 59,64 |
| MNLI → RTE | 81,77 | 68,23 | 84,38 | 84,38 | 83,33 |
| MNLI → CB | 93,30 | 77,68 | 92,41 | 85,71 | 92,86 |
| IMDb → Yelp | 21,61 | 51,82 | 60,42 | 55,73 | 60,29 |

## 2. Bằng chứng có thể đọc được ở đâu?

Trong lần chạy này, h là vector 1.024 chiều tại vị trí mở đầu của decoder sau khi đã nhìn encoder. z là vector log xác suất của tất cả câu trả lời hợp lệ, gồm cả EOS. z dùng nhiều bước decoder. Head residual dự đoán bằng z + Wh + b. Vì vậy **head thắng chưa chứng minh tín hiệu đến từ h**. Có thể chỉ cần hiệu chỉnh z. Đối chứng linear bỏ z, còn scores chỉ xử lý z. Các kết quả cụ thể nằm trong [bảng 2](Phu_luc/output/proposal_cl/transfer4/tables.md).

Một phép can thiệp rẻ hơn phân tích từng tầng là thay riêng h và z ở đầu vào head rồi học lại W, b trên cùng fold. Đặt T là backbone, S là nguồn thật. Phép thử sau được thêm sau khi xem điểm head. Sai số do seed và test vẫn còn. Mỗi ô là accuracy trung bình ở N = 128 trên tập test đầy đủ, đơn vị %.

| Cặp | hT, zT | hS, zT | hT, zS | hS, zS |
|---|---:|---:|---:|---:|
| Yelp → Amazon | 35,29 | 50,65 | 56,51 | 59,64 |
| MNLI → RTE | 77,34 | 80,86 | 83,59 | 83,33 |
| MNLI → CB | 93,75 | 91,52 | 90,62 | 92,86 |
| IMDb → Yelp | 24,09 | 52,60 | 47,79 | 60,29 |

Nguồn hoán vị P là đối chứng gần hơn về input và tần suất đáp án. [Tất cả lượt chạy](Phu_luc/output/proposal_cl/transfer4/cross.csv) dùng đúng cùng quy tắc chọn L2 với head chính, các ô đường chéo được kiểm tra khớp từng dự đoán.

| Cặp | hP, zP | hS, zP | hP, zS | hS, zS |
|---|---:|---:|---:|---:|
| Yelp → Amazon | 35,94 | 53,12 | 55,73 | 59,64 |
| MNLI → RTE | 69,92 | 84,51 | 84,24 | 83,33 |
| MNLI → CB | 78,57 | 91,96 | 86,16 | 92,86 |
| IMDb → Yelp | 51,95 | 60,03 | 56,64 | 60,29 |

- **Amazon** có tín hiệu ở cả hai đường. Giữ z của nguồn thật, đổi h từ T5 sang nguồn thật chỉ thêm 3,13 điểm. Giữ z của T5, cùng thay đổi đó thêm 15,36 điểm. Hai kênh mang thông tin trùng nhau, không cộng hai hiệu để báo phần trăm đóng góp.
- **RTE** có thể lấy phần lớn lợi ích bằng điểm nhãn của MNLI. Điểm cao hơn 0,26 khi dùng hT cùng zS so với hS cùng zS không đủ chứng minh ưu thế. So cả linear với linear trên backbone để tránh phóng đại lợi ích do chênh hiệu chỉnh z.
- **CB** là phản ví dụ cho quy tắc “hơn shuffle tức là nguồn có ích”. Với head, nguồn đúng hơn shuffle 14,29 điểm, nhưng thấp hơn T5 0,89 điểm. Tập CB chỉ 56 câu. Khoảng cách 0,89 bằng nửa câu đúng trung bình mỗi lượt.
- **Yelp** cho thấy vai trò của trạng thái decoder khi đổi bộ nhãn. Giữ z của IMDb hoán vị và thay riêng h bằng IMDb thật đạt 60,03, rất gần 60,29 khi cả hai từ IMDb thật. Nhưng ngay IMDb hoán vị cũng tăng mạnh so với backbone. Không được quy toàn bộ phần tăng đó cho nhãn thật.

Hai can thiệp này đo nơi có thể *đọc* tín hiệu ở đầu ra. Chúng không định vị nơi tạo ra nó trong 144 phép chiếu q/v. h và z phụ thuộc cùng một mạng và mức logit thay đổi có thể làm thay đổi độ khó của hồi quy residual. Không dùng kết quả để tuyên bố tri thức nằm trong decoder, A hay B.

## 3. Điều gì xảy ra với cách đọc sau khi cập nhật?

Huấn luyện bản sao của expert nguồn trên 64 câu đầu trong 16 bước. Chỉ dùng 64 câu cuối để học riêng bộ đọc trước và sau cập nhật. Giữ cùng fold và quy tắc chọn L2. Cột giữ nguyên áp nguyên head học từ h trước cập nhật lên h sau. Các cột dùng test đầy đủ. Nhánh cập nhật đã thấy thêm 64 câu nên đây là phép dò cơ chế.

| Cặp | Forced trước | Forced sau | Linear trước | Giữ nguyên | Linear sau | Residual trước | Residual sau |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Yelp → Amazon | 56,25 | 48,05 | 52,86 | 47,66 | 53,91 | 56,64 | 56,77 |
| MNLI → RTE | 82,55 | 78,78 | 83,46 | 78,52 | 81,77 | 84,11 | 81,38 |
| MNLI → CB | 82,14 | 93,75 | 90,62 | 91,52 | 92,41 | 88,39 | 92,41 |
| IMDb → Yelp | 40,36 | 39,06 | 57,29 | 32,68 | 51,69 | 55,73 | 53,65 |

**IMDb → Yelp.** Trước khi học Yelp, linear đạt 57,29. Áp nguyên head đó sau 16 bước LoRA chỉ còn 32,68. Học lại bộ đọc trên cùng 64 câu cuối đưa kết quả lên 51,69. Cả bốn tổ hợp đều tăng khi khớp lại, một tổ hợp còn vượt điểm trước cập nhật. Khoảng cách còn lại −5,60 điểm, khoảng theo câu [−9,77 đến −1,30]. Chỉ một tổ hợp có head mới vượt trước. Khả năng dùng lại bộ đọc và độ dễ học một bộ đọc mới là hai tính chất phân biệt được.

**Yelp → Amazon.** Head cũ giảm 5,21 điểm, nhưng head khớp lại chênh +1,04 so với trước cập nhật với khoảng [−1,69 đến +3,78]. Trong cùng phép thử này, điểm forced của mô hình không head lại giảm 8,20. Chỉ định vị thất bại bằng điểm đầu ra sẽ đưa ra kết luận quá mạnh. Trên RTE, linear khớp lại thay đổi −1,69 và CB +1,79, cả hai khoảng theo câu đều chứa 0.

Một phép đọc thất bại có thể do cách phối hợp giữa h và bộ đọc thay đổi. Sai số sau khi học lại còn phụ thuộc quy mô và phân bố của 64 ví dụ. Chưa đo trực tiếp mức quên của expert cũ vì bản gốc không bị cập nhật.

## 4. Có thể nói tiết kiệm tám lần số nhãn không?

Đối chiếu phụ trên cùng 96 câu hoặc 56 ở CB. Cả ba cột trừ **LoRA độc lập học 128 câu**. Trực tiếp dùng nguồn thật và tập nhãn đích. Hai cột sau được dùng 16 nhãn đích với điều kiện đủ lớp.

| Cặp | Trực tiếp | Warm start 16 | Head 16 |
|:--|--:|--:|--:|
| Yelp → Amazon | +10,42 | −0,52 | +10,42 |
| MNLI → RTE | +0,26 | +0,26 | +1,30 |
| MNLI → CB | −11,61 | −6,70 | −8,04 |
| IMDb → Yelp | −10,68 | −12,50 | +3,91 |

Trên Amazon, head 16 hơn độc lập 128 tới 10,42 điểm nhưng dùng trực tiếp cũng đạt cùng chênh lệch. Trên Yelp, head 16 hơn dùng trực tiếp 14,58 điểm, còn hiệu so với độc lập 128 là +3,91 với khoảng theo câu từ −4,17 đến +11,72. CB lại thua rõ ở ngân sách thấp. Chưa thể báo một hệ số tiết kiệm nhãn chung.

[Chi tiết 64 + 64 và so sánh ngân sách](Phu_luc/output/proposal_cl/transfer4/probe.md) · [Từng tổ hợp đổi chéo](Phu_luc/output/proposal_cl/transfer4/cross.csv) · [Mốc bổ sung vào thiết kế](Phu_luc/output/proposal_cl/transfer4/addenda.md)

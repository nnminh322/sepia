# Đối chứng bổ sung sau khi thấy kết quả chính

Backbone T5-Large không sinh ra nhãn hợp lệ trên tập mới. Bổ sung kiểm tra sau khi đã chấm ba nhánh. Không sửa phép thử chính. Mục tiêu là ước lượng lợi ích của việc khớp từng phân phối Yelp với đúng review sau khi giữ phân phối soft target theo từng nhãn.

Giữ D1–D5 và 3 seed. Trong 64 câu được chọn của từng cặp, gom theo đúng nhãn, xáo thứ tự mỗi nhóm rồi dịch vòng một vị trí. Dùng NumPy seed 701000 + 1000 × số bộ + seed student. Chuyển toàn bộ logits theo token, cùng chuỗi gold và prefix. Mọi câu nhận donor khác chính nó, mỗi donor được dùng đúng một lần trong từng epoch. Mặt nạ, tổng hệ số, hệ số từng câu, dropout, optimizer, loss giám sát, batch và lịch bước như nhánh Yelp. Mỗi cặp dùng một hoán vị trong cả hai epoch. Giữ phân phối đích trên cả nhóm theo nhãn, có thể đổi phân phối trong minibatch, KL và gradient.

Báo Yelp − hoán vị cùng nhãn và hoán vị − không KD theo cùng cách tính như protocol.md. Nếu ghép đúng giúp hơn hoán vị, có tín hiệu rằng thông tin riêng của từng câu có ích. Nếu hai nhánh gần nhau, chưa phân biệt được vai trò của tri thức theo nhãn và regularization. Vì cả hai đều có thông tin từ Yelp, phép thử này không chứng minh regularization thuần túy. Dùng một hoán vị cho mỗi cặp và phân tích thăm dò, không dùng để chọn checkpoint.

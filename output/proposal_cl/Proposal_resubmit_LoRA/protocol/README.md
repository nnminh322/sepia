# Cách sử dụng giao thức

Chạy `python3 selector.py` để kiểm tra các nhánh quyết định với ví dụ tổng hợp. Tệp này dùng thư viện chuẩn Python 3.10+. Đây là tham chiếu cho quy tắc chọn, chưa nối với trình huấn luyện LoRA.

## Thứ tự thực hiện

1. Kiểm toán nhóm văn bản trùng, loại các ví dụ chấm đã dùng trong huấn luyện và tra các manifest cũ. Nếu không đủ mẫu chưa dùng để xác nhận, báo đúng phạm vi là đánh giá lại. Ghi hash tập chấm, mã và cấu hình trước khi chạy. Không dùng kết quả test để điều chỉnh giao thức.
2. Với tác vụ đầu tiên học I8. Từ tác vụ thứ hai chỉ các I8 độc lập trong prefix được làm nguồn. Chỉ chọn theo T và V. Tại thời điểm quyết định, tập chấm không xuất hiện trong tiến trình chọn. Tách khoảng 1/4 số nhóm làm V bằng seed rút mẫu. Trong T, mọi phép chọn penalty dùng cùng ba fold và chỉ fit chuẩn hóa trên train fold.
3. Lưu L của mỗi tác vụ khi còn train hiện tại. Phương án mặc định là ridge đa lớp trên encoder và decoder T5 gốc, đầu ra one-hot, intercept không phạt, chọn mức phạt qua ba fold trên lưới 10 mũ −4 tới 10 mũ 2 với khoảng cách nửa đơn vị log10. Đầu đích dùng softmax với CE. L của tác vụ hiện tại chỉ trở thành nguồn sau khi hoàn thành chính nó.
4. Truyền danh sách cha đủ điều kiện theo thời gian và trung bình NLL ngoài fold của B+L vào shortlist. Sau đó sắp lại tối đa hai ID được giữ theo trình tự lịch sử và gọi select_source bằng NLL ngoài fold của F. Tại bước chọn dựa trên T, không dùng V. Nếu cần ước lượng không thiên lệch hiệu năng chọn siêu tham số, dùng lớp đánh giá ngoài T.
5. Với nguồn đã chọn, chọn trước một đường đóng băng theo NLL trên T. Với I8 và R2 cùng nhận L của nguồn đó, học thử q bước trên T. Truyền cho choose ba vector loss trên V theo đúng cùng thứ tự mã câu và group_ids. Lưu cả U trên V bằng loss B+L trừ loss F của cùng nguồn. Không dùng F* tính trên test ở bước này. Khi kho trống sau khởi động, đặt residual=None.
6. Khởi tạo lại, khớp chuẩn hóa và bộ đọc trên toàn bộ n, dùng lại các lựa chọn đã khóa, học đủ K bước nếu cần LoRA. Phiên bản vận hành chỉ lưu tensor và thống kê gộp cần thiết. Kho động không nhận đường của các đối chứng. Bản ghi checkpoint của các phương pháp đối chứng phải được tách khỏi chính sách.
7. Chỉ dùng audit_final khi chạy phân tích hậu nghiệm trên cùng kho và cùng tập ứng viên. Đối số label là NLL của B+L, source là NLL của F. selected là NLL thật của đường đã chọn và học lại. Khi không có nguồn thì U và G không xác định. Không gán giá trị 0. Trong kho động so AP giữa các chính sách, tránh dùng regret của một bước như chênh lệch nhân quả cho cả chuỗi.

## Ký hiệu các cấu hình

B là T5 gốc và đầu đọc. B_L có thêm điểm nguồn. F thêm trạng thái expert. I2, I8, I10 là LoRA độc lập theo hạng. warm8 sao chép LoRA cũ và đặt lại optimizer. R2_fit học α, R2_fixed1 giữ α bằng một và R2_fixed0 tắt nguồn. Các nhánh cập nhật trong đối chứng cơ chế nhận cùng khối B và L. Thêm I8 thuần không L và đối chứng xáo ngoài ma trận. R2_fixed0 phải khớp I2 trước huấn luyện khi dùng đúng cùng hạt giống và chuẩn hóa.

## Nhật ký

Ghi mỗi lượt theo order, task, nguồn được phép, nguồn chọn, n, split hash, seed và draw. Lưu loss ngoài fold T, trung bình, SE ghép cặp trên V, q, quyết định và chi phí chọn. Sau khi khóa model, lưu NLL, accuracy đúng đường và tự route, thay đổi trên task cũ, số tham số mới, byte lưu trữ, số forward, token, thời gian và bộ nhớ đỉnh. Tách các kết quả theo câu ở môi trường đánh giá khỏi kho mà hệ thống học tiếp có thể truy cập.

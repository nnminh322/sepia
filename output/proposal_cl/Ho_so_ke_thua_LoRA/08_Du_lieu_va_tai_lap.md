# 08 · Tìm dữ liệu, kiểm tra và tính lại kết quả

## Bản lưu có những gì?

Từ thư mục này, mở [phụ lục theo câu hỏi](Phu_luc/README.md). Bản sao giữ cấu trúc đường dẫn của dự án. Trọng tâm kiểm định bốn cặp nằm trong [transfer4](Phu_luc/output/proposal_cl/transfer4/README.md). Các báo cáo tiền đề vẫn mang kết luận ở thời điểm chúng được viết.

| Muốn kiểm tra | Tệp hoặc thư mục |
|---|---|
| Ngân sách khóa trước thí nghiệm | [plan.md](Phu_luc/output/proposal_cl/transfer4/plan.md), [design.json](Phu_luc/output/proposal_cl/transfer4/design.json), [addenda.md](Phu_luc/output/proposal_cl/transfer4/addenda.md) |
| Từng dự đoán và cập nhật | [pred](Phu_luc/output/proposal_cl/transfer4/pred/), [runs](Phu_luc/output/proposal_cl/transfer4/runs/), [routes.csv](Phu_luc/output/proposal_cl/transfer4/routes.csv) |
| Trung bình và số theo seed | [results.csv](Phu_luc/output/proposal_cl/transfer4/results.csv), [per_run.csv](Phu_luc/output/proposal_cl/transfer4/per_run.csv) |
| Hiệu ghép cặp, bootstrap | [deltas.csv](Phu_luc/output/proposal_cl/transfer4/deltas.csv), [paired.csv](Phu_luc/output/proposal_cl/transfer4/paired.csv) |
| Head và chọn hệ số | [fits.csv](Phu_luc/output/proposal_cl/transfer4/fits.csv), [base-fits.csv](Phu_luc/output/proposal_cl/transfer4/base-fits.csv), [shuffle-fits.csv](Phu_luc/output/proposal_cl/transfer4/shuffle-fits.csv) |
| Hoán đổi nguồn của h và z | [cross.csv](Phu_luc/output/proposal_cl/transfer4/cross.csv), [dự đoán](Phu_luc/output/proposal_cl/transfer4/cross/) |
| Khả năng đọc trước và sau cập nhật | [probe.csv](Phu_luc/output/proposal_cl/transfer4/probe.csv), [probe_deltas.csv](Phu_luc/output/proposal_cl/transfer4/probe_deltas.csv), [dự đoán](Phu_luc/output/proposal_cl/transfer4/probe/) |
| So sánh ngân sách chéo | [fewshot.csv](Phu_luc/output/proposal_cl/transfer4/fewshot.csv) |
| Bảng đầy đủ xuất từ mã | [tables.md](Phu_luc/output/proposal_cl/transfer4/tables.md), [probe.md](Phu_luc/output/proposal_cl/transfer4/probe.md) |

## Cách đọc CSV

- `t` là đích. `draw` là lượt rút 0 hoặc 1. `seed` là 7 hoặc 27. `n` là số câu đích duy nhất và `k` là số bước của nhánh LoRA cùng mốc. Head không chạy theo số bước này. `m` là số câu chấm.
- `scope=common` dùng cùng 96 câu hoặc 56 ở CB trên toàn đường học. `scope=full` dùng 192 hoặc 56 ở 128/32. Không cộng hai scope. Tập nhỏ là một phần của tập lớn.
- `ind`, `related`, `other`, `shuffle` là LoRA độc lập, cùng họ, khác họ và xáo nhãn nguồn. `direct_*` là không khớp thêm trên đích. `head`, `linear`, `scores` lần lượt là head residual, linear chỉ dùng h và hiệu chỉnh chỉ dùng z. Tiền tố `base_` hoặc `shuffle_` chỉ nguồn của bộ đọc.
- `forced`, `greedy`, `invalid`, `auc`, `route`, `routed_emit` là %. `routed_forced` vẫn cung cấp bộ nhãn đúng khi đi sai, chỉ dùng chẩn đoán. Ô trống là không áp dụng. `format_nll`, `cond_nll`, `nll` có đơn vị nat mỗi câu.
- `delta` là a trừ b. `positive` là số tổ hợp có hiệu dương, không nhất thiết tốt hơn khi đo loss hoặc tỷ lệ sai. `tie` đếm hòa, `lo` và `hi` là phân vị bootstrap theo câu. Các số được làm tròn khi trình bày. Tính hiệu từ số gốc.
- Tệp `shuffle_*.json` lưu hoán vị chỉ số, số nhãn trùng và hash nguồn. CSV của kiểm tra cơ chế ghi `pre` trước, `post` sau và `unchanged` khi giữ bộ đọc cũ.

## Kiểm tra không làm thay đổi bản lưu

Giải nén nếu dùng ZIP. Đứng tại thư mục có tệp này và chạy lệnh đầu để đối chiếu SHA-256 với danh mục. Lệnh thứ hai thực hiện thêm bước tính lại bảng từ dự đoán trên một bản sao tạm.

```sh
python3 kiem_tra.py
python3 kiem_tra.py --recompute
```

Lệnh đầu chỉ cần thư viện chuẩn. Bước thứ hai cần Python từ 3.11, NumPy và SciPy. Bộ dùng để kiểm tra tại máy chạy là Python 3.11.13, NumPy 2.4.6 và SciPy 1.17.1. Không cần GPU để tính lại. Script đối chiếu chín bảng CSV/Markdown và dữ liệu hình, tổng cộng mười tệp. Nó không huấn luyện lại model hay tạo lại dự đoán gốc. Danh mục checksum không tự liệt kê chính nó. Hash kiểm tra sự toàn vẹn của bản sao, không xác nhận giá trị khoa học của kết luận.

## Ranh giới tái lập

- Có 64 log nhánh, mỗi log năm mốc và hash 320 checkpoint. Có 550 tệp dự đoán trong pred, 16 trong probe và 16 trong cross. Sáu nguồn hoán vị có ghi nhận cấu hình. Không đồng nhất hash checkpoint với chính checkpoint.
- Mã gốc, trọng số lớn, kho dữ liệu và cache huấn luyện được giữ nguyên ở dự án gốc. Trong dự án sepia, bắt đầu từ `output/proposal_cl/transfer4/protocol.md`. Cache thiết lập trước đây là `~/Library/Caches/sepia-ag128/transfer4`. Môi trường MLX, T5-Large, kho checkpoint O4 và dữ liệu gốc là điều kiện để huấn luyện lại.
- Bản lưu kèm mã và bảng lịch sử để tra cứu. Một số thư mục ngoài phạm vi có ghi chú thay cho tensor hoặc tập dữ liệu. Không chạy lệnh huấn luyện trực tiếp trong bản lưu. Các trang so sánh cũ trong phụ lục dùng thuật ngữ theo đợt chạy cũ.
- Để đối chiếu, [chương 03](03_Giao_thuc.md) mô tả cấu hình. [Chương 07](07_Huong_phat_trien.md) là kế hoạch sau kiểm định, chưa phải đầu ra của các script.

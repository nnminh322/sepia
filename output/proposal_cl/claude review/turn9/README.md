# Turn 9 · Hình học tại điểm đọc và phổ kernel (thăm dò)

Phân tích đầy đủ: https://claude.ai/artifact/2FqRoYpY8RRMvFSZ4UAcqo

Chỉ đọc `output/o4_readout/features/*.npz` (trạng thái h 1.024 chiều tại vị trí đầu decoder) và nhãn trong `output/o4_readout/detail/*.csv`. Chỉ dùng phần câu test có nhãn (56 đến 192 câu mỗi đích). Không chạy mô hình, chỉ cần NumPy. Chạy từ chính thư mục này, kết quả tái lập đúng từng byte.

```sh
python3 geo.py                                   # ghi ket_qua_hinh_hoc_lop.csv
python3 geo2.py > ket_qua_pc.txt
python3 geo3.py > ket_qua_pho_va_duong_hoc.txt
```

| Tệp | Nội dung |
|---|---|
| ket_qua_hinh_hoc_lop.csv | Hình học đa tạp lớp theo Sorscher và cộng sự 2022: signal, D, R2, độ chồng tín hiệu và nhiễu, sai số dự báo 5-shot (pred_err2), độ đúng prototype 1-shot và 5-shot (p1, p5), tỷ lệ phương sai do nhãn (eta, eta_null là mức nền hoán vị), và thống kê của độ dịch chuyển h_nguồn trừ h_T5 (d_*) |
| ket_qua_pc.txt | Tỷ lệ phương sai của PC1, phần năng lượng nhãn vượt mức nền nằm trong PC1, và 5-shot sau khi bỏ 1 hoặc 3 thành phần chính đầu hoặc chuẩn hóa từng chiều (không dùng nhãn) |
| ket_qua_pho_va_duong_hoc.txt | C(k): tỷ lệ năng lượng ma trận nhãn trong k vector riêng đầu của kernel, và độ đúng của ridge với n nhãn rút từ chính tập này (40 lần chia, độ phạt chọn bằng leave-one-out) |

Giới hạn: C(k) dùng toàn bộ nhãn của tập dùng để chấm nên tương quan với đường học có phần vòng lặp. Các cặp không độc lập (nguồn lặp ở seed 43) và nguồn đã được chọn trước bằng 32 câu có nhãn. Đây là phép đo thăm dò, chưa phải kiểm định.

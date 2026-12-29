# turn11: thử nhanh các ý tưởng method trên đặc trưng đã lưu

Chỉ dùng NumPy và các tệp `o4_readout/features/*.npz` có sẵn. Không sửa tệp nào ngoài thư mục này. Hai script đọc lại các hàm trong `../turn10/tien_cuu.py`.

- `ghep_truc.py` ghi `ket_qua_ghep_truc.txt`: so sánh ba cách dùng nguồn trên 37 cặp (dùng trọn nguồn, chọn T5 hoặc nguồn bằng LOO, T5 cộng 4 trục của nguồn), và thử ghép trục của hai nguồn cùng lúc trên 9 đích có hai nguồn.
- `hieu_suat.py` ghi `ket_qua_hieu_suat.txt`: độ chính xác của T5 và của từng nguồn ở 8, 16, 32, 64, 128 nhãn (hiệu suất nhãn), và phép thử định luật bảo toàn: thêm k trục vô ích so với bớt k nhãn.

Chạy: `python3 ghep_truc.py` rồi `python3 hieu_suat.py` (mặc định đọc `../../../o4_readout`).

Kết luận ngắn:
1. Chọn T5 hoặc nguồn bằng LOO đã gần trần (TB +9,76 so với T5 ở 32 nhãn, cặp xấu nhất -1,35). T5 cộng 4 trục kém hơn (+6,45, xấu nhất -2,99). Ghép trục hai nguồn không hơn chọn một nguồn (56,11 so với 56,08).
2. Hiệu suất nhãn là hiệu ứng lớn nhất: SST-2 với nguồn Yelp ở 8 nhãn đạt 80,3, cao hơn T5 ở 128 nhãn (77,6).
3. Thêm 4 trục nhiễu làm mất nhiều hơn bớt 4 nhãn (-5,0 so với -1,2 ở 32 nhãn), nên cận "k trục tốn tối đa k nhãn" không đúng về định lượng ở cỡ mẫu này.

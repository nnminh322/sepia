# Turn 10 · Kiểm tra tiến cứu, đối chứng không nhãn, luật phổ, trục nhãn

Chỉ đọc `output/o4_readout/features`, `output/o4_readout/design.json`, `output/o4_direct/design.json`. Chỉ cần NumPy, không chạy T5. Biểu diễn là trạng thái decoder 1.024 chiều, không có encoder, nên mốc T5 ở đây yếu hơn mốc encoder cộng decoder của turn8.

```sh
G=<thư mục output>
python3 tien_cuu.py $G 20            # ghi tc.pkl trong thư mục hiện tại
python3 phan_tich.py $G > ket_qua_tien_cuu.txt
python3 them.py $G > ket_qua_bo_sung.txt
python3 ly_thuyet.py $G > ket_qua_ly_thuyet_pho.txt
python3 gai.py $G > ket_qua_truc_nhan.txt
python3 kiem.py                       # LOO dạng đóng khớp với vét cạn
```

- tien_cuu, phan_tich, them: chỉ số tính từ nhãn support (128 câu train), lợi ích đo trên test tách biệt. p1.0 là đặc trưng gốc, p0.5/p0.25/p0.0 là làm phẳng phổ dần tới whitening, rm1/rm3 là bỏ 1/3 thành phần chính đầu.
- ly_thuyet: kiểm tra công thức đường học của kernel ridge. Dùng toàn bộ nhãn của quần thể, nên kiểm tra lý thuyết, không phải bộ dự báo triển khai được.
- gai: T5 cộng k thành phần chính đầu của nguồn, thành phần chính học không cần nhãn.

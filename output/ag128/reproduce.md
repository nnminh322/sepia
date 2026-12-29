# Dữ liệu và cách chạy lại

## Đọc số liệu trên máy bất kỳ

Từ thư mục sepia, chạy Python có NumPy với các lệnh sau. Không cần máy Mac, GPU, cache embedding hoặc checkpoint để kiểm tra các CSV. Các lệnh này dựng lại các bảng và trang so sánh, giữ nguyên CSV theo từng mẫu.

```bash
python3 output/ag128/summary.py
python3 output/ag128/mechanism.py
python3 output/ag128/compare.py
```

`summary.py` kiểm tra 128 dòng train, 192 dòng chấm, không trùng nhóm, tần suất teacher của F/G, calibration của E, tổng trọng số, thứ tự batch, thông tin checkpoint, nhãn và các điểm ghép cặp. Tệp `TASK-7-ARM.csv` có index gốc theo train.json, mã băm nhóm, dự đoán chuẩn hóa và các điểm số. Tệp cùng tên đuôi .json là lịch sử train. `TASK.json` có 320 index, mã băm prompt và thống kê geometry cho các dòng học. `TASK_kd.json` có xác suất hỗ trợ nhãn, mask và hệ số cuối theo từng teacher. Hai tập tin này không chứa văn bản đầu vào.

Các khoảng 95% lấy phân vị 2,5 và 97,5 từ 10.000 lần bootstrap ghép cặp. Mỗi lần lấy 192 nhóm có hoàn lại trong mỗi task, dùng cùng chỉ số cho mọi nhánh. Điểm chung là trung bình ba task, tương đương trung bình 576 quan sát vì phân bổ bằng nhau. Các lát cắt MultiRC được resample riêng. Khoảng này có điều kiện theo ba task và bộ trọng số, không điều chỉnh đa so sánh và không bao gồm bất định do seed hoặc chọn tập train. Điểm EM là phần trăm. Hiệu EM tính bằng điểm phần trăm. NLL tính trung bình trên token gold gồm EOS của từng mẫu rồi trung bình mẫu, thấp hơn tốt hơn. Đối chứng buộc chọn dùng tổng log xác suất mỗi chuỗi nhãn gồm EOS trên cùng prompt, có thể chịu ảnh hưởng của độ dài nhãn. Greedy không bị giới hạn theo tập nhãn và dừng ở EOS hoặc 12 token.

Các adapter student cũng có bản sao trong [weights](weights/). Tệp [modules.json](weights/modules.json) ghi thứ tự các module để nạp ma trận. Tên H chỉ áp dụng cho Amazon. Tệp [amazon_placebo.json](amazon_placebo.json) lưu vị trí dòng cho phân phối teacher sau phép hoán vị trong nhóm cùng teacher, cùng nhãn. Vị trí tính từ 0 trong 128 dòng đầu của amazon.json.

## Tái lập toàn bộ

Dùng máy Apple Silicon có Metal, Python 3.11 và uv. Bản chạy này dùng Apple M4, 16 GB. Các phiên bản nằm trong [requirements.txt](requirements.txt). Từ root sepia cần các đường dẫn sau.

- `data/CL_Benchmark/Long_Sequence`, cấu hình O4 trong data/t5_configs và source src/sigroute.
- [design.py](../gap_audit/design.py), [support.csv](../gap_audit/support.csv) để loại mẫu pilot cũ và [inputs.csv](../resubmit/inputs.csv) để kiểm tra SHA-256.
- `SIG_ARCHIVE` mặc định là `$HOME/Desktop/sepia`, cần embeddings_t5/t5-large/Long_Sequence và logs_and_outputs/sigroute_t5l_long_order4_gainlora_s7/outputs. Danh sách file trọng số đã dùng trong [checkpoints.json](checkpoints.json).
- [backbone.py](backbone.py) lấy Google T5-Large revision 150ebc2c4b72291e770f58e6057481c8d2ed331a và kiểm tra SHA-256. File safetensors khoảng 2,95 GB. Code chỉ tải model công khai. Dữ liệu, teacher và student được xử lý cục bộ.

Chạy `bash output/ag128/run.sh`. Thư mục tính toán AGWORK mặc định là `$HOME/Library/Caches/sepia-ag128`. Script có thể dùng lại trọng số và logits đã hoàn thành. Khi thay code, seed hoặc dữ liệu, dùng thư mục AGWORK mới và bản sao mới của output/ag128 để không ghi đè bằng chứng trước đó. Đối với một lần tái lập độc lập, có thể sao chép các tệp .py, .sh, viewer.template và requirements.txt sang một thư mục con mới của output rồi chạy run.sh ở đó với AGWORK mới. Không đặt biến PY nếu muốn dùng venv do script tạo.

Mỗi checkpoint student trong AGWORK có tên TASK-7-ARM.npz. Hai mảng A và B dạng fp32 xếp theo tên 144 module q/v theo thứ tự từ điển (bỏ hậu tố .weight). Chúng có kích thước (144, 8, 1024) và (144, 1024, 8). Khi ghép vào backbone dùng hệ số 4. Hash tệp đi kèm mỗi log và mỗi dự đoán. Các checkpoint gốc giữ nguyên. MLX và Transformers có sai số số học, xem [model_check.json](model_check.json) và [loss_check.json](loss_check.json). Đối chiếu model dùng hai input RTE và LoRA MNLI. Đối chiếu loss dùng logits student tổng hợp, logits teacher trên batch thực và phép tính CE, KD của PyTorch. Không coi hai implementation hoặc training trajectory giống nhau từng bit.

# Khi ngữ cảnh cạnh tranh với yêu cầu hiện tại

[Phụ lục tiếng Anh](appendix.tex) · [Bản PDF](../pdf/routing_access_appendix.pdf) · [Điểm và độ lệch chuẩn](scores.csv) · [Khoảng ước lượng](paired.csv) · [Chuỗi task](trajectories.csv) · [Thêm một ID](competition.csv) · [Đối chứng cùng cặp ID](matched.csv)

## Kết luận nghiên cứu

TRACE phân biệt tám nguồn dễ dàng trên mẫu thử dù bản thân các bài toán đòi hỏi nhiều năng lực. Một nghiên cứu về định tuyến cần kiểm tra trường hợp ngữ cảnh mang thông tin về một task hợp lệ khác. Khi nhánh tương ứng xuất hiện, những truy vấn cũ vốn được xử lý đúng có thể mất đường truy cập. Một kiểm tra hữu ích là so hai phép thêm ứng viên vào cùng bank với nguyên trạng điểm của các ID cũ.

**Research gap.** In parameter-isolated continual learning, retaining an expert preserves the option of using it. It does not ensure that the router will keep selecting it. Standard source-ID results leave open whether the router distinguishes the current request from another valid task represented in its context. In particular, they do not quantify how much additional access is lost when that contextual competitor becomes available, holding old scores and candidate identities under control.

**Research question.** For an unchanged earlier request, does admitting an expert associated with its context displace the correct route more often than admitting a matched alternative, and can a router use helpful context while limiting that displacement?

Phân biệt ba số đo. Chính xác ID sau cùng có cả các lỗi từ lần đầu gặp task. Độ giảm trên một tập truy vấn cố định qua thời gian đo thay đổi truy cập ròng, gồm cả sửa và mất. Mức mất thêm do một đối thủ cụ thể được đo bằng chênh lệch giữa hai phép thêm ID. Chỉ trong phép thử cuối với metric cố định, thêm một ID không thể sửa một thứ hạng sai giữa các ID cũ. Vì vậy hiệu sau thêm cũng là chênh lệch số câu từng đúng bị mất. Cả ba đều khác mức mất đáp án thực.

## Ranh giới với prior work

[EPI](https://aclanthology.org/2023.acl-long.612/) đã dùng thống kê trên backbone đóng băng với tâm theo lớp và covariance chung. [GeoRoute](https://arxiv.org/html/2612.34486v1) dùng các không gian con của hidden states và đo định tuyến khi không cho tên task. Có thể giữ nguyên toàn bộ hàm điểm của mỗi nhánh và vẫn đổi dự đoán khi thêm một ứng viên. Việc phân biệt ngữ cảnh liên quan trong hội thoại cũng đã được nghiên cứu, ví dụ [Discerning the Relevant Context](https://aclanthology.org/N19-1057/). Không tuyên bố phát minh pooling theo lượt, khám phá đầu tiên về thay đổi argmax hay kết luận mọi router dựa vào shortcut. Phần đóng góp cần kiểm chứng là phép đo tách tác động của danh tính đối thủ khỏi vai trò của nó trong ngữ cảnh, và phương pháp giữ được lợi ích của ngữ cảnh khi có đối thủ đó.

## Bằng chứng và giới hạn

- [TRACE](https://arxiv.org/abs/2310.06762) là đối chứng nguồn. TF-IDF đạt 99,80%, T5-Large và MiniLM 99,88% mỗi mô hình. Hai tập NumGLUE chung phần mở đầu đạt 99,69% với T5 khi chấm trong cả bank. Tỷ lệ token lạ trên C-STANCE cao, cần báo riêng. Không dùng những số này thay điểm benchmark TRACE chính thức.
- [MMLU](https://huggingface.co/datasets/cais/mmlu) là đối chứng phân biệt 57 chuyên ngành, T5 đạt 63,27%. Ít mẫu fit và chuyên ngành có thể chồng lấn. Sai ID chuyên ngành chưa đủ chứng minh chọn sai năng lực.
- [QuAIL](https://github.com/text-machine-lab/quail) là đối chứng âm cho nhu cầu dùng ngữ cảnh khi đoán loại câu hỏi. TF-IDF trên câu hỏi đạt 75,69%. Mọi đoạn văn ở đây đều phải cắt, không suy ra mô hình giải được reading comprehension khi thiếu đoạn văn.
- [SGD](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) là bằng chứng chính. So với chỉ mã hóa lượt hiện tại, đọc vị trí lượt hiện tại sau contextualization thêm 6,13 điểm với T5 và 4,24 với MiniLM. Năm support seed dùng lại cùng evaluation nên khoảng 95% bootstrap ghép cặp lấy mẫu theo hội thoại, cố định mô hình. Các kiểm tra vị trí và tăng trọng số xuất hiện sau khi xem kết quả ban đầu.
- 961 lượt có đủ cả ID hiện tại lẫn ID trước đó trong bank. 932 lượt thuộc 22 ID có từ hai loại tiền nhiệm trở lên. Với mỗi mục tiêu và cặp tiền nhiệm A/B, tạo cùng một bank sáu ID có mục tiêu nhưng thiếu cả A và B. Trên các hội thoại sau A, so thêm A với thêm B. Trên các hội thoại sau B, đảo vai trò. Cân bằng hai phía, rồi trung bình qua cặp trong mỗi mục tiêu, cuối cùng qua mục tiêu. Giữ metric của bank ban đầu. Chênh lệch T5 toàn câu +8,96 điểm và MiniLM +15,92, giảm về −0,63 và +0,47 khi đọc vị trí lượt hiện tại. Hiệu âm nhỏ là chênh lệch giữa hai tổn thất. Các khoảng bỏ từng mục tiêu trong matched.csv chỉ là độ nhạy.
- Ngữ cảnh trong hội thoại được quan sát tự nhiên. Phép thêm ứng viên được kiểm soát, quá trình phân công lịch sử thì không. Không coi 111 cặp trong 22 mục tiêu là 111 task độc lập. Chỉ một bộ chuyển ý định tự nhiên. Đánh giá khi đã biết ranh giới, hai encoder đóng băng, chưa có dấu hiệu cho phép khẳng định một cơ chế phổ quát. Thí nghiệm này không huấn luyện hoặc chạy expert, không đo answer forgetting.
- Chuẩn cần vượt là đọc vị trí hiện tại sau mã hóa chung, chỉ mã hóa lượt hiện tại, TF-IDF, và các cách đọc linear trên cùng đặc trưng. Nếu không có method nào vượt được chuẩn này ở truy vấn tự nhiên giữ riêng, nên thu hẹp tuyên bố về đóng góp định tuyến. Bước xác nhận có giá trị nhất là lặp phép thử trên benchmark hội thoại khác với nhánh thực sự thực thi tác vụ và đếm câu mất, câu cứu ở đúng thời điểm thêm đối thủ.

## Dữ liệu và tái lập

[Thiết kế](protocol.md) · [Quy ước sau kiểm đếm](analysis_plan.md) · [Đối thủ ghép cặp](matched.md) · [Vị trí](position.md) · [Trọng số](sensitivity.md). Đây là ghi chép nội bộ theo trình tự thử nghiệm. Không có đăng ký độc lập. Dùng 5 seed 7, 27, 47, 71, 97 với cùng pool, mốc SigRoute chỉ dùng 7. Các phần dữ liệu gốc của 3 bộ tải ngoài dùng revision cố định. TRACE lấy từ thư mục LLM-CL-Benchmark_5000, không dùng thêm Lima, không dùng eval. Đường dẫn gốc mặc định ở ~/Desktop/sepia/TRACE-Benchmark/LLM-CL-Benchmark_5000. Đổi bằng biến TRACE_DIR. [Danh sách hash](trace_locked.csv). Chạy trên Apple Silicon, [phiên bản thư viện](../ag128/requirements.txt), PyArrow 20 được cài riêng vào cache nếu thiếu. T5-Large bfloat16 MLX, MiniLM PyTorch trên MPS. Dùng [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) ở cấp hidden state, không mặc định sử dụng API sentence-transformers. Các task ID trong một số bảng được viết bằng số chỉ vị trí theo thứ tự alphabet bắt đầu từ 0, xem labels.csv. Các file pred.csv chứa kết quả cho mọi ID.

Từ gốc sepia, chạy kiểm tra nhanh không nạp model, hoặc lặp đầy đủ khi có model và dữ liệu cục bộ. AGWORK mặc định ở ~/Library/Caches/sepia-ag128, cần t5/model.safetensors và t5/tokenizer.json. PY trỏ đến Python có các thư viện trên. Chạy lại sẽ ghi đè các bảng sinh từ script. File TeX là snapshot đã rà, không tự đổi số khi chạy lại.

```sh
PY=python3 bash output/access_v1/run.sh verify
bash output/access_v1/run.sh
bash output/access_v1/build.sh
```

Mã lõi sử dụng ba module đã có trong repo gồm output/ag128/t5mlx.py, output/id_ext/encode.py và output/id_ext/common.py, cùng src/sigroute. Để đưa vào bài, dùng appendix.tex sau lệnh appendix, gói booktabs và các mục trong references.tex, kiểm tra trùng khóa trích dẫn với bản chính. Bảng thiết kế ở dạng một cột rộng. Không đưa cache trọng số hoặc dữ liệu thô vào commit. Mỗi bảng kèm số liệu chi tiết có thể truy ngược theo seed, chỉ số trong file index và ID nguồn. Các bảng steps.npz ghi kết quả từng câu theo seed, thứ tự, cách đọc, kích thước bank và hai can thiệp, với −1 cho các hàng chưa đủ điều kiện.

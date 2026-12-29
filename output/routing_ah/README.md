# Khi thêm expert, có cần đổi cách đọc câu?

[Biểu đồ tương tác](compare.html) · [Thiết kế, giới hạn, tái lập](protocol.md) · [Kết quả tổng hợp](results/summary.csv) · [Từng bước](results/steps.csv) · [Chênh lệch ghép cặp](results/paired.csv)

**Quyết định nghiên cứu** — Chưa nên chọn attention thay đổi theo tập expert làm contribution 1. Đối thủ nào xuất hiện có ảnh hưởng rõ đến lỗi. Giá trị của việc đổi cách đọc theo đối thủ lại rất nhỏ trong các phép thử này. Trên FewRel, chọn đúng biểu diễn cố định ngay từ đầu tạo ra chênh lệch lớn nhất.

## 1. A–H và đối chứng học chung

Accuracy cuối chuỗi sau khi chọn nhóm và áp dụng head, tính bằng %. Mỗi ô là trung bình ± độ lệch chuẩn giữa năm chuỗi. E, F, G lấy trung bình ba seed trong từng chuỗi. Hai bộ intent gồm thứ tự chính thức và bốn hoán vị. FewRel dùng năm lần chia và sắp lớp theo EoE. Cả ba dùng T5-Large đóng băng, head OAS riêng từng nhóm. Đây là kiểm tra ở mức phân loại, chưa đo trên LoRA thực.

| Router | BANKING77 | CLINC150 | FewRel |
|---|---:|---:|---:|
| A · Mean, cosine | 81,27 ± 0,38 | 87,89 ± 0,30 | 55,38 ± 0,64 |
| B · Mean, Mahalanobis | **90,67 ± 0,12** | **95,23 ± 0,12** | 67,09 ± 0,63 |
| C · Không gian con PCA | 88,81 ± 0,21 | 92,50 ± 0,09 | 60,91 ± 0,74 |
| D · 32 token đầu | 90,58 ± 0,17 | 95,21 ± 0,12 | 63,79 ± 0,75 |
| E · Học attention ở task 1 rồi đóng băng | 88,27 ± 0,43 | 90,89 ± 0,58 | **74,57 ± 1,39** |
| F · Cập nhật attention tuần tự | 79,53 ± 1,10 | 85,38 ± 1,39 | 71,09 ± 1,10 |
| G · Học lại attention trên train đã mở | 88,13 ± 0,20 | 90,87 ± 0,15 | 74,22 ± 0,30 |
| H · Biết task ID | 98,18 ± 0,18 | 99,52 ± 0,08 | 93,70 ± 0,26 |
| J · Logistic học chung trên mean | 92,46 ± 0,10 | 96,39 ± 0,07 | 71,18 ± 0,66 |

In đậm phương pháp cao nhất trong A–F. G và J có quyền xem lại dữ liệu cũ. H được cấp nhóm đúng. J trừ B là **+1,79 / +1,16 / +4,10 điểm**. Bootstrap mô tả theo lớp cho các khoảng 95% lần lượt là [0,99, 2,66], [0,68, 1,70], [2,81, 5,49]. Không dùng ngưỡng 2 điểm như một phép kiểm định.

**Chuyển pooling sang lớp mới.** Khi chấm lớp trực tiếp trên các nhóm sau task 1 ở cuối chuỗi, E thắng B 0/15 lần trên BANKING77, 0/15 trên CLINC150 và 15/15 trên FewRel. Điểm E so với B lần lượt là 87,82 so với 90,45, 90,65 so với 95,20 và 75,28 so với 66,38. Các lớp sau đã có dữ liệu để fit tâm. Chỉ query attention được chuyển nguyên trạng. Không suy ra forward transfer của expert.

## 2. Cạnh tranh mạnh hơn có buộc phải đổi pooling?

Dùng cùng mẫu cũ và cùng scorer cuối, mở đúng một nhóm mới với số lớp cố định. Đối thủ gần được chọn theo cosine tâm train, đối thủ ngẫu nhiên lấy kỳ vọng trên mọi nhóm hợp lệ. Hai bên dùng cùng số ứng viên.

| Trên các câu đúng trước can thiệp | BANKING77 | CLINC150 | FewRel |
|---|---:|---:|---:|
| Mất khi thêm nhóm gần nhất với B | 2,87% | 1,33% | 8,18% |
| Mất khi thêm nhóm ngẫu nhiên với B | 1,57% | 0,32% | 3,87% |
| Đảo chiều giữa B và E khi đổi đối thủ | 0,086% | 0,101% | 0,636% |
| Lợi ích chọn B/E theo lớp cũ và đối thủ so với chỉ theo lớp cũ | +0,015 | +0,009 | +0,041 điểm |

Hai dòng cuối dùng tập con mà **cả hai** cách đọc đều đúng trước can thiệp. Đảo chiều đòi hỏi cùng một câu, có đối thủ khiến chỉ B đúng và một đối thủ khác khiến chỉ E đúng. Dòng cuối chọn view trên dữ liệu giữ riêng rồi chấm test. Các tỷ lệ này có mẫu số khác hai dòng đầu. [Chi tiết từng phép thử](protocol.md) · [Bảng tổng hợp](results/views.csv)

**Phép thử mạnh hơn trên FewRel.** So B với Pair, tức nối hai span theo vai trò. Đảo chiều có ở 0,584% mẫu đủ điều kiện. Trên cùng tập, luôn dùng B đạt 96,325% ID, luôn dùng Pair đạt 98,644%, chọn theo lớp cũ đạt 98,620%, còn biết thêm đối thủ đạt 98,657%. Lợi ích so với luôn dùng Pair chỉ **0,013 điểm**. Các điểm gần 99% thuộc bài kiểm tra có điều kiện, không thể so trực tiếp với accuracy cuối chuỗi.

Có tín hiệu phụ thuộc đối thủ, nhưng cách chọn theo dữ liệu giữ riêng gần như không cải thiện so với view cố định mạnh. Phép thử còn cho biết lớp cũ khi chọn view, một lợi thế không có ở inference thực. Ngược lại, điều kiện cùng đúng ban đầu loại những ca khó, chỉ thay một nhóm mỗi lần và thử một số view hữu hạn. Kết quả không bác bỏ mọi dạng thông tin phụ thuộc đối thủ.

## 3. FewRel và điều kiện dừng của review

| Biểu diễn | Chiều | ID nhóm | Sau head | Lớp trực tiếp |
|---|---:|---:|---:|---:|
| Mean toàn câu, B | 1.024 | 69,61 | 67,09 | 66,56 |
| Trung bình bốn marker | 1.024 | 76,61 | 73,60 | 74,19 |
| Trung bình hai span | 1.024 | 76,86 | 73,66 | 74,52 |
| Hiệu hai span | 1.024 | 79,32 | 75,84 | 76,88 |
| Nối hai span, Pair | 2.048 | 85,39 | **81,61** | **83,65** |
| Logistic chung trên hai span nối | 2.048 | 87,63 | 83,68 | 86,18 |

1. Giữ nguyên cấu hình Mahalanobis và head, Pair hơn B **14,53 điểm**. Hiệu hai span hơn trung bình 2,18 điểm với cùng số chiều trong cả năm chuỗi, nhưng khoảng bootstrap theo lớp [−0,21, 4,70] còn rộng. Vẫn cần tách tác dụng của vai trò, kích thước và covariance. [Mã FeatureExtractor của EoE](https://github.com/NLPWM-WHU/EoE-CRE/blob/6b279b251c5a124c3711eeef2e806206f893fc00/models/FeatureExtractor.py#L185-L205) đã nối hai span, nên Pair là đối chứng.
2. Với Pair, logistic chung hơn OAS **2,07 điểm**, dao động 1,79–2,36 theo chuỗi và khoảng bootstrap theo lớp [1,39, 2,79]. Với trung bình hai span, mức tăng là 3,13 điểm. Kết luận dừng theo ngưỡng 2 điểm phụ thuộc biểu diễn và bộ phân loại được chọn.
3. **Head có thể làm mất điểm.** Dùng dự đoán lớp trực tiếp của Pair đã đạt 83,65%, gần bằng 83,68% của logistic chung qua head. Điều này đặt ra yêu cầu cho expert thật. Phải chứng minh nhánh chuyên biệt tăng chất lượng so với dự đoán trực tiếp bằng cùng đặc trưng. Không thể gọi khoảng cách tới H là lượng điểm có thể thu hồi.

## 4. Phần nào thực sự do học tuần tự?

| Giảm trên cùng mẫu cũ, điểm % | BANKING77 | CLINC150 | FewRel |
|---|---:|---:|---:|
| B từ khi học xong nhóm đến cuối | 4,03 | 2,04 | 11,95 |
| Đổi sang scorer cuối, chỉ cho phép nhóm ban đầu | 0,45 | 0,19 | 0,58 |
| Sau đó cho phép thêm các nhóm còn lại | 3,58 | 1,86 | 11,37 |
| J học lại từ đầu từng bước, tổng giảm | 3,00 | 1,37 | 10,02 |

B có thống kê đủ để khôi phục đúng mô hình batch. Mọi dự đoán lớp cuối đều trùng trong kiểm tra B. Phân rã trên phụ thuộc thứ tự can thiệp và làm tròn. J thay cả họ classifier lẫn quyền truy cập dữ liệu. H cấp thêm thông tin. Vì vậy H−J không định danh được phần thuần do nhiều lớp, còn J−B không định danh được phần thuần do CL. [Dữ liệu từng chuỗi](results/decomposition.csv)

**Can thiệp giữ nguyên query F cuối.** Tính lại các tâm và scatter trên train đã mở bằng chính query đó nâng F từ 79,53 lên 87,75 trên BANKING77, 85,38 lên 90,30 trên CLINC150 và 71,09 lên 76,53 trên FewRel. Điều này định lượng tác hại khi so query hiện tại với thống kê từ nhiều phiên bản cũ. Phép sửa cần truy cập dữ liệu cũ. F sau khi tính lại vẫn thấp hơn B trên intent và thấp hơn Pair trên FewRel. Khi cho G số cập nhật bằng tổng số bước của F, kết quả lần lượt là 89,25 / 92,22 / 78,54. [Các đối chứng](results/diagnostics.csv)

## 5. Đọc lại turn3 và quyết định cho bài

- Theo chính thứ tự lớp turn3, B/J đạt 90,68/92,34 trên BANKING77 và 95,67/96,36 trên CLINC150. Với nhãn chính thức của CLINC150, B/J là 95,40/96,47. Trên BANKING77 gốc, giảm **lớp trực tiếp** là 4,28 và 3,18 điểm, cùng chiều 4,59 và 3,15 của review. Không gộp chỉ số này với giảm **sau head**. Khác biệt triển khai gồm T5 MLX, không cắt ở 48 token. Mã chuyen_giao.py tính độ lệch chuẩn token trên cả test. Mã giam_chung.py chỉ xét nhóm 1 và 8 của CLINC150 khi đo lớp cũ. Lần chạy này dùng train bước 1 để chuẩn hóa attention và toàn bộ nhóm cũ để đo giảm.
- [InfoCL, §3](https://arxiv.org/html/2310.06362v1) đã phân tích biểu diễn đủ cục bộ nhưng có thể thiếu trên toàn chuỗi và dùng replay. [CEAR](https://arxiv.org/pdf/2305.06620) đã nghiên cứu nhầm lẫn khi quan hệ tương tự xuất hiện. [EoE, bảng 2–3](https://aclanthology.org/2024.findings-acl.83.pdf) đã đo task identification và ảnh hưởng của độ gần trong hệ chuyên gia. 87,2% của EoE là ID, khác accuracy sau head ở đây. T5 đóng băng cũng không trực tiếp kiểm tra cơ chế nén khi huấn luyện encoder của InfoCL.
- **Kết luận cho resubmit.** Giữ phép kiểm tra đối thủ và đối chứng cập nhật thống kê làm bằng chứng phân tích. Dừng nhánh attention động hiện tại ở vai trò contribution chính. Nếu tiếp tục, ưu tiên so expert LoRA với classifier trực tiếp trên cùng Pair, cùng dữ liệu và ngân sách. Chỉ đầu tư cơ chế cập nhật router nếu một view học được thật sự thắng view cố định mạnh và lợi ích bị mất khi buộc cập nhật không replay. Hiện tại chưa thấy đủ hai điều kiện.

[Mã chạy](run.sh) · [Dữ liệu theo chuỗi](results/by_stream.csv) · [Sai khác dự đoán B/J](results/contrasts.csv) · [Phản biện gốc](../proposal_cl/claude%20review/turn3/Contribution_1_da_du_vung_chua.md)

# Đọc cùng một biểu diễn trước và sau cập nhật LoRA

Phân tích thăm dò, tách khỏi tiêu chí chính. Trước là nguồn thật ở bước 0. Sau là bản sao của nguồn đó đã học 16 bước trên 64 câu đầu của task đích. Giữ cố định backbone. Mỗi head chỉ được học trên 64 câu cuối, hoàn toàn tách khỏi 64 câu đầu. Test gồm 192 câu, riêng CB 56. Mỗi số là accuracy trung bình của hai lượt rút × hai seed, đơn vị %.

Forced dùng điểm nhãn của mô hình, không học head. Linear chỉ đọc trạng thái đầu decoder. Cột giữ nguyên áp trọng số và bias của linear cũ lên trạng thái mới. Linear sau khớp lại trên đúng 64 câu cuối với cùng fold CV. Residual còn nhận thêm điểm nhãn.

| Cặp | Forced trước | Forced sau | Linear trước | Giữ nguyên | Linear sau | Residual trước | Residual sau |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Yelp → Amazon | 56,25 | 48,05 | 52,86 | 47,66 | 53,91 | 56,64 | 56,77 |
| MNLI → RTE | 82,55 | 78,78 | 83,46 | 78,52 | 81,77 | 84,11 | 81,38 |
| MNLI → CB | 82,14 | 93,75 | 90,62 | 91,52 | 92,41 | 88,39 | 92,41 |
| IMDb → Yelp | 40,36 | 39,06 | 57,29 | 32,68 | 51,69 | 55,73 | 53,65 |

## Chênh lệch ghép cặp

Khoảng 95% chỉ theo câu test, lấy trung bình bốn tổ hợp trước khi bootstrap. Thắng/hòa/thua đếm theo tổ hợp.

| Cặp | Đối chiếu | Điểm | Khoảng theo câu | Thắng/hòa/thua |
|:--|:--|--:|--:|--:|
| Yelp → Amazon | post_linear − pre_linear | +1,04 | [−1,69 đến +3,78] | 2/0/2 |
| Yelp → Amazon | unchanged_linear − pre_linear | −5,21 | [−8,33 đến −2,08] | 0/0/4 |
| Yelp → Amazon | post_linear − unchanged_linear | +6,25 | [+3,26 đến +9,24] | 3/0/1 |
| Yelp → Amazon | post_head − pre_head | +0,13 | [−2,60 đến +2,73] | 2/0/2 |
| Yelp → Amazon | post_forced − pre_forced | −8,20 | [−13,67 đến −2,73] | 0/0/4 |
| MNLI → RTE | post_linear − pre_linear | −1,69 | [−4,30 đến +0,91] | 0/0/4 |
| MNLI → RTE | unchanged_linear − pre_linear | −4,95 | [−7,94 đến −1,95] | 0/0/4 |
| MNLI → RTE | post_linear − unchanged_linear | +3,26 | [+1,04 đến +5,47] | 4/0/0 |
| MNLI → RTE | post_head − pre_head | −2,73 | [−5,60 đến +0,39] | 0/0/4 |
| MNLI → RTE | post_forced − pre_forced | −3,78 | [−7,29 đến −0,26] | 1/0/3 |
| MNLI → CB | post_linear − pre_linear | +1,79 | [−1,34 đến +5,36] | 2/1/1 |
| MNLI → CB | unchanged_linear − pre_linear | +0,89 | [−1,34 đến +3,57] | 1/2/1 |
| MNLI → CB | post_linear − unchanged_linear | +0,89 | [−1,79 đến +4,02] | 2/1/1 |
| MNLI → CB | post_head − pre_head | +4,02 | [0,00 đến +8,49] | 3/0/1 |
| MNLI → CB | post_forced − pre_forced | +11,61 | [+5,36 đến +18,75] | 4/0/0 |
| IMDb → Yelp | post_linear − pre_linear | −5,60 | [−9,77 đến −1,30] | 1/0/3 |
| IMDb → Yelp | unchanged_linear − pre_linear | −24,61 | [−29,69 đến −19,53] | 0/0/4 |
| IMDb → Yelp | post_linear − unchanged_linear | +19,01 | [+14,58 đến +23,57] | 4/0/0 |
| IMDb → Yelp | post_head − pre_head | −2,08 | [−7,16 đến +3,12] | 2/1/1 |
| IMDb → Yelp | post_forced − pre_forced | −1,30 | [−8,59 đến +6,12] | 1/0/3 |

Một head cũ thất bại có thể do thay đổi hệ tọa độ hoặc độ lớn của h. Linear sau kém hơn linear trước cho biết thông tin khó khai thác hơn với bộ đọc và ngân sách này. Chưa thể kết luận thông tin biến mất. Mô hình sau có thêm 64 câu huấn luyện nên các cột trên không thay thế so sánh cùng ngân sách ở bảng chính.

## Dữ liệu đích ít có bù được bằng lịch sử không?

Kiểm tra phụ trên cùng 96 câu hoặc 56 ở CB. warm16 và head16 được dùng 16 nhãn đích với nguồn đã huấn luyện. zero dùng trực tiếp nguồn khi được cho tập nhãn đích. ind128 học LoRA mới trên 128 nhãn. Đây là các đối chiếu tại ngân sách cụ thể. Không suy ra hệ số giảm nhãn hay chọn mốc có lợi.

| Cặp | Đối chiếu | Điểm | Khoảng theo câu | Thắng/hòa/thua |
|:--|:--|--:|--:|--:|
| Yelp → Amazon | warm16 − ind128 | −0,52 | [−5,47 đến +4,69] | 2/0/2 |
| Yelp → Amazon | head16 − ind128 | +10,42 | [+3,12 đến +17,71] | 4/0/0 |
| Yelp → Amazon | zero − ind128 | +10,42 | [+3,39 đến +17,45] | 4/0/0 |
| Yelp → Amazon | warm16 − zero | −10,94 | [−17,45 đến −4,17] | 0/0/4 |
| Yelp → Amazon | head16 − zero | 0,00 | [−3,39 đến +3,39] | 1/2/1 |
| MNLI → RTE | warm16 − ind128 | +0,26 | [−4,69 đến +5,21] | 1/1/2 |
| MNLI → RTE | head16 − ind128 | +1,30 | [−3,91 đến +6,51] | 3/0/1 |
| MNLI → RTE | zero − ind128 | +0,26 | [−5,47 đến +5,99] | 2/0/2 |
| MNLI → RTE | warm16 − zero | 0,00 | [−4,69 đến +4,69] | 1/2/1 |
| MNLI → RTE | head16 − zero | +1,04 | [−0,78 đến +2,86] | 2/2/0 |
| MNLI → CB | warm16 − ind128 | −6,70 | [−12,05 đến −1,79] | 0/0/4 |
| MNLI → CB | head16 − ind128 | −8,04 | [−14,29 đến −2,68] | 0/0/4 |
| MNLI → CB | zero − ind128 | −11,61 | [−18,75 đến −5,36] | 0/0/4 |
| MNLI → CB | warm16 − zero | +4,91 | [0,00 đến +10,27] | 4/0/0 |
| MNLI → CB | head16 − zero | +3,57 | [−0,89 đến +8,48] | 2/2/0 |
| IMDb → Yelp | warm16 − ind128 | −12,50 | [−23,70 đến −1,04] | 0/1/3 |
| IMDb → Yelp | head16 − ind128 | +3,91 | [−4,17 đến +11,72] | 3/0/1 |
| IMDb → Yelp | zero − ind128 | −10,68 | [−22,40 đến +1,30] | 0/0/4 |
| IMDb → Yelp | warm16 − zero | −1,82 | [−3,65 đến −0,26] | 2/1/1 |
| IMDb → Yelp | head16 − zero | +14,58 | [+5,21 đến +23,96] | 4/0/0 |

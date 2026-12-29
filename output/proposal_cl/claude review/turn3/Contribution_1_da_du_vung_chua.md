# Contribution 1 đã đủ vững chưa

29 thg 12, 2026 · @Nguyễn Nhật Minh

Chưa. Số liệu đo đúng, nhưng chưa chứng minh điều contribution 1 muốn nói. Trên BANKING77, chỉ khoảng 1,7 trong 7,6 điểm là thu hồi được, kể cả khi được train chung trên toàn bộ dữ liệu. Phần lớn còn lại là do phân biệt 77 lớp khó hơn phân biệt 11 lớp.

## Khoảng cách 7,53 điểm không phải là chỗ để cải thiện

Oracle task ID thu hẹp 77 lựa chọn xuống 11, nên luôn cao hơn. Câu cần hỏi là một router được xem toàn bộ dữ liệu cùng lúc đạt bao nhiêu. Tôi tái lập thí nghiệm, thêm router đó, và giữ nguyên các head.

| Accuracy cuối chuỗi (%) | BANKING77 | CLINC150 |
| --- | --- | --- |
| Mahalanobis tích luỹ tuần tự | 90,55 | 95,60 |
| Router hồi quy logistic, train chung | 92,24 | 96,22 |
| Biết đúng task ID | 98,18 | 98,80 |
| **Phần thu hồi được** | **1,69 trong 7,63** | **0,62 trong 3,20** |

Số tái lập lệch tối đa khoảng 0,2 điểm so với file của bạn, có thể do khác độ chính xác số khi chạy T5.

Hai kiểm tra khác cũng cho thấy điều này:

- **Cách chia task gần như không ảnh hưởng.** Xáo ngẫu nhiên thứ tự lớp 5 lần, điểm cuối vẫn nằm trong 90,4 đến 90,7.
- **Một phần nhãn bị sai.** Một [nghiên cứu về lỗi nhãn của BANKING77](https://aclanthology.org/2022.insights-1.19) ước tính hơn 1.400 trong 10.003 câu train có thể sai nhãn. Trong 297 câu mà Mahalanobis sai, router train chung cũng sai 200 câu, và 163 câu sai về cùng một lớp.

## Mức giảm trên task cũ phần lớn không do học tuần tự

Tôi train lại từ đầu trên toàn bộ dữ liệu ở từng bước, tức là không có gì để quên, rồi đo lại trên lớp cũ của BANKING77. Bảng này chấm dự đoán trực tiếp trên mọi lớp, không qua head.

| Bộ phân loại | Lúc lớp mới được học | Cuối chuỗi | Giảm |
| --- | --- | --- | --- |
| Mahalanobis tích luỹ | 94,70 | 90,11 | 4,59 |
| Train chung lại từ đầu | 95,38 | 92,23 | 3,15 |

Vậy khoảng hai phần ba mức giảm vẫn còn khi không học tuần tự. Thêm ứng viên thì câu đang đúng chỉ có thể thành sai, nên con số 97 câu mất do cạnh tranh là điều gần như chắc chắn xảy ra. Kết quả âm ở mục 4.4 cũng nói cùng một ý: router tuần tự và router train chung cùng loại cho quyết định giống hệt nhau.

## Attention pooling chưa giữ được lợi thế trên benchmark chuẩn

Tôi học extractor trên vài nhóm đầu của BANKING77, đóng băng nó, rồi chấm trên intent chưa học. Số là trung bình 2 thứ tự lớp × 2 seed, route bằng Mahalanobis.

| Số nhóm dùng để học | Mean, không học | Mean và phép chiếu | Attention và phép chiếu |
| --- | --- | --- | --- |
| 1 | 90,6 | 90,6 | 87,5 |
| 3 | 90,7 | 90,5 | 88,7 |

Attention thua trong cả 8 lần chạy. Với một seed học trên cả 7 nhóm, nó vẫn thấp hơn mean pooling (89,7 so với 90,4). Lợi thế 57,7 điểm ở turn2 vì thế mới chỉ đúng cho câu ghép có dòng chỉ dẫn tách rời. Bản thử này không có dữ liệu đối chứng, nên chưa loại hẳn attention.

## Những kết luận nào đã vững

| Kết luận | Độ vững |
| --- | --- |
| Router Mahalanobis mất điểm khi số task tăng, dù head đóng băng | Vững, nhưng không mới |
| Khoảng cách 7,53 điểm là động lực cho một router mới | Không vững |
| Route theo chỉ dẫn không phải lúc nào cũng tốt nhất (75,42 so với 84,92) | Đáng tin, mới có một checkpoint |
| Thông tin phân biệt thay đổi khi tập expert mở rộng | Chưa được đo, mới có ví dụ minh hoạ |

Với dòng cuối, cần lưu ý Mahalanobis đã dùng hướng khác nhau cho mỗi cặp task. Vì vậy phải cho thấy nó thất bại ở đâu, không chỉ so với attention có vector cố định.

## Phần nào đã có người công bố

| Ý định đưa vào contribution 1 | Đã có ở đâu |
| --- | --- |
| Expert không quên, nhưng chọn sai expert làm mất điểm | [Kim et al., NeurIPS 2022](https://arxiv.org/pdf/2211.02633) tách bài toán thành dự đoán trong task và dự đoán task ID, rồi chứng minh cần cả hai |
| Task ID kém dần khi thêm task, do các lớp gần nghĩa | [EoE, 2024](https://aclanthology.org/2024.findings-acl.83.pdf) đo trên expert LoRA không replay: 91,8 xuống 87,2 trên FewRel, từ task 6 đến task 10 |
| Lớp cũ mất điểm khi lớp tương tự xuất hiện | [CEAR, ACL 2023](https://arxiv.org/pdf/2305.06620) đo mức giảm theo độ tương tự trên FewRel và TACRED |
| Thông tin đủ cho task cũ trở nên thiếu khi có task mới | [InfoCL, 2023](https://arxiv.org/html/2310.06362v1) nói gần đúng ý này, trên cả quan hệ và intent, có dùng replay |

Bài InfoCL là bài cần lo nhất, vì nó đụng trực tiếp câu hỏi nghiên cứu ở mục 6. Điểm còn khác là expert cô lập và không replay.

## Contribution 1 nên viết thế nào

Không nên viết: “chúng tôi phát hiện khả năng truy cập expert suy giảm khi thêm task”. Có thể viết theo hướng sau:

> **Một phép chẩn đoán tách khoảng cách đến oracle task ID thành ba phần: phần do bài toán có nhiều lớp hơn, phần do router, và phần do học tuần tự. Trên các benchmark chuẩn, phép này cho biết phần nào thật sự thu hồi được.**

Hướng này dùng được cả các kết quả âm đã có. Nó cũng trả lời câu reviewer từng hỏi: vì sao cần router phức tạp khi thống kê đơn giản đã đủ. Tôi chưa tìm thấy bài nào làm đúng phép tách này cho expert cô lập trong NLP, nhưng tôi mới tìm nhanh, chưa rà soát đầy đủ.

Đây là contribution dạng phân tích. Nó cần đi kèm một method hoặc một kết luận đủ bất ngờ, nếu không sẽ khó đứng một mình ở ARR.

## Cần gì để gọi là vững

1. **FewRel theo đúng giao thức EoE.** Đây là phép thử quan trọng nhất. EoE còn cách trần khoảng 13 điểm ở task ID. Nếu train chung cũng chỉ hơn router vài điểm, nên dừng hướng cải tiến router.
2. **Expert LoRA thật.** BANKING77 mới dùng head thống kê trên cùng một embedding, nên chưa nói được về expert.
3. **Trần mạnh hơn.** Thêm một encoder được fine-tune chung, vì trần hiện tại bị giới hạn bởi T5 đóng băng.
4. **Lặp lại.** Ít nhất 5 thứ tự lớp và 3 seed, kèm một backbone khác.
5. **Nhãn sạch.** Báo thêm kết quả trên BANKING77 đã lọc lỗi nhãn.

Điều kiện dừng nên chốt trước khi chạy: nếu phần thu hồi được dưới 2 điểm trên cả ba benchmark, không xây method routing mới.

## Giới hạn của phép thử này

Trần được đo bằng hồi quy logistic trên embedding T5-Large đóng băng. Một representation tốt hơn có thể vượt trần này. Attention được thử chỉ có một query tuyến tính và không có dữ liệu đối chứng. FewRel, LoRA và backbone khác chưa được chạy.

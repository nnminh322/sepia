# Khi nào một nhiệm vụ đáng để lại một LoRA cho các nhiệm vụ sau?

**Ghi chú nghiên cứu cho bản sửa SigRoute.** Các kết quả dưới đây thuộc giai đoạn thăm dò trên T5-Large. Phần đề xuất tách riêng những giả thuyết cần kiểm chứng. [Thiết kế và thời điểm bổ sung đối chứng](plan.md) · [Bảng chính](macro.csv) · [Theo nhiệm vụ](by_task.csv) · [Quy trình tái lập](reproduce.md)

## 1. Bài toán

Trong thiết kế ban đầu, mỗi nhiệm vụ có một LoRA và một địa chỉ để truy xuất LoRA đó. Thiết kế này gắn ba quyết định với nhau. Hệ thống cần biết người dùng yêu cầu làm gì, cần chọn cách học yêu cầu đó với số nhãn hạn chế, và cần quyết định giữ lại những thay đổi nào để phục vụ quá trình học về sau. Chỉ quyết định đầu tiên nhất thiết diễn ra trên từng truy vấn. Hai quyết định sau diễn ra khi còn dữ liệu có nhãn của nhiệm vụ hiện tại.

Hãy xét một hệ đã học IMDb và đang tiếp nhận Yelp. Hệ có thể dùng biểu diễn IMDb và học một đầu phân loại năm mức cho Yelp. Nếu cách này đủ tốt, việc huấn luyện thêm một LoRA Yelp có vẻ lãng phí. Nhưng sau khi xóa dữ liệu Yelp, hệ không thể quay lại học một LoRA từ những nhận xét năm mức này khi Amazon xuất hiện. Chi phí cơ hội của quyết định bỏ qua Yelp phụ thuộc vào phần mà Yelp có thể bổ sung **khi IMDb đã có sẵn**. So Yelp với một backbone trống sẽ tính cả những gì IMDb có thể đã cung cấp.

Vì thế, trước hết cần đo lợi ích của lịch sử đối với việc học nhiệm vụ hiện tại. Hai hệ nhận cùng các mẫu đích, cùng quyền biết ID và tập nhãn, cùng cơ chế thích nghi. Một hệ truy cập những cập nhật cũ, hệ còn lại chỉ truy cập backbone. Chênh lệch sau khi học là lợi ích của lịch sử ở ngân sách đó. Tiếp theo, muốn biết giá trị của riêng một lần học trong quá khứ, ta giữ nguyên phần lịch sử còn lại và chỉ thay đổi việc cho phép dùng cập nhật của lần ấy. Đó là hai phép so sánh khác nhau. Đánh giá quên khi thiếu ID là phép thử thứ ba.

## 2. Các cách tiếp cận gần nhất

[Veniat và cộng sự](https://arxiv.org/abs/2012.12631) đã nghiên cứu sử dụng lại và mở rộng mạng theo module. [MoCL](https://aclanthology.org/2024.naacl-short.39/) kết hợp module mới với module đã học trong mô hình ngôn ngữ. [LiteLoRA](https://arxiv.org/abs/2606.28117) khai thác sự trùng lặp giữa các không gian LoRA để quyết định khi nào cần thêm adapter. [GeoRoute](https://arxiv.org/abs/2612.34486) dùng hình học để đề cử expert, rồi kiểm tra tính tương thích của câu trả lời và lợi ích trực tiếp trước khi cho phép chia sẻ. Các tiền lệ này khiến một gate chọn giữa dùng lại và tạo mới khó đứng riêng như đóng góp chính.

Cũng đã có nghiên cứu về khoảng cách giữa đầu ra đang dùng và thông tin đọc được khi học lại head, chẳng hạn [Three-Interface Diagnosis](https://arxiv.org/abs/2611.30151), và về cách đánh giá CL sau thích nghi với ít mẫu, chẳng hạn [Re-Evaluating Continual Learning with Few-Shot Adaptation](https://arxiv.org/abs/2606.03843). Việc fit thêm head hoặc vẽ đường học tự nó chưa tạo thành điểm mới. Câu hỏi hẹp hơn ở đây là liệu **quyết định lưu một cập nhật dựa trên lợi ích tức thời có đánh mất khả năng học từ nó về sau** trong một hệ đóng băng, không lưu mẫu cũ và có ngân sách hữu hạn. Đây là khoảng trống cần kiểm tra trong dòng phương pháp đang so sánh. Chưa có cơ sở tuyên bố tính đầu tiên trên toàn bộ CL.

## 3. Bằng chứng buộc phải thay đổi lập luận

### Teacher làm đúng và student học tốt hơn là hai hiện tượng khác nhau

Trong [thí nghiệm A–G](../ag128/README.md), trên ba nhiệm vụ với 128 mẫu mỗi nhiệm vụ, thêm KD vào nhánh B giúp tăng ròng 22 câu đúng trên 576. Hoán vị danh tính teacher giữa các mẫu vẫn tăng 23 câu. Trên [năm bộ Amazon rời nhau, mỗi bộ ba seed](../amazon_teacher/README.md), student đạt 41,94% khi không KD, 39,95% với backbone và 43,28% với Yelp. Chênh lệch Yelp so với không KD là +1,34 điểm, khoảng bootstrap 95% từ −4,03 đến +6,22. Đảo logits giữa các review có cùng nhãn vẫn đạt 43,63%.

Phép đảo thứ hai giữ thông tin ở cấp lớp và phá liên kết với từng review. Nó làm yếu giả thuyết rằng student cần phân bố mềm riêng của từng ví dụ. Nó vẫn cho phép cả tác dụng điều chuẩn lẫn thông tin đã học ở cấp lớp. Chưa thể quy toàn bộ lợi ích cho một trong hai. Việc chỉnh tiếp trọng số KD hay cách lấy mẫu sẽ khó trả lời câu hỏi về tri thức.

### Học lại đầu ra có ích, nhưng phần nào đã có trong mô hình nền?

Trong [105 cặp có thứ tự](../o4_direct/README.md), chỉ Yelp → Amazon vượt LoRA đích 128 mẫu khi dùng thẳng expert cũ để sinh. Khi [cố định nguồn theo điểm chọn nhãn trên 32 mẫu](../o4_readout/README.md), trung bình 14 nhiệm vụ tăng từ 20,53% khi sinh tự do lên 60,13% khi buộc chọn nhãn và 71,90% khi học hiệu chỉnh đầu ra. LoRA đích đạt 70,82%. Đây là bằng chứng cho thấy cách đọc quyết định đáng kể kết quả. Các nguồn cũ được học với ngân sách lớn hơn, nên chưa thể gán mức tăng này cho việc học tuần tự với 128 mẫu.

[Giữ duy nhất LoRA MNLI học 128 mẫu](../o4_sequential/README.md) rồi học từng head hiệu chỉnh chỉ đạt 64,54%. So với kho cũ, cả nguồn, dữ liệu huấn luyện nguồn và số ứng viên đều thay đổi. [Đối chứng trên backbone](../cl_axis/README.md) còn cho thấy chỉ cần cho head tuyến tính chọn đọc encoder hoặc decoder gốc đã đạt 71,00%. Cho chọn thêm decoder MNLI tăng 0,44 điểm, bỏ COPA chỉ còn 0,04 điểm. Trên Amazon, decoder MNLI đạt 48,61%, vượt decoder gốc 20,66 điểm nhưng chỉ vượt encoder gốc khoảng 1,74 điểm. Mọi kết luận về kế thừa phải sống sót qua đối chứng mạnh này.

Điểm trung bình cũng che khuất hai loại lỗi. Yahoo đạt 41,84% với lựa chọn trên backbone và 55,21% khi học LoRA riêng. AGNews cho thứ tự ngược lại, 85,42% và 73,09%. Khoảng cách này đủ để đặt câu hỏi về cách thích nghi. Nó chưa cho phép chẩn đoán rằng backbone thiếu kiến thức, vì hai đường còn khác nhau về cách đọc, mục tiêu và tối ưu.

## 4. Thí nghiệm bổ sung trên các LoRA 128 mẫu

Tôi dùng lại đúng 14 đích sau MNLI trong O4, ba seed 7, 27, 47 và 2.351 câu đánh giá mỗi seed. Với mỗi đích, tôi giữ tên nguồn đi trước đã chọn ở thí nghiệm trước rồi thay trọng số bằng LoRA student của chính nguồn đó học 128 mẫu. Bốn vị trí đọc gồm encoder và decoder gốc, encoder và decoder khi bật LoRA nguồn. Mỗi vị trí dùng cùng loại head tuyến tính học từ 128 mẫu đích, chọn bằng NLL trên ba fold rồi fit lại. Mỗi nhiệm vụ chỉ dùng một vị trí khi chấm. Các phép đo đều biết ID.

**Giới hạn quan trọng.** Tên nguồn đã được chọn bằng checkpoint cũ ngân sách lớn trên 32 mẫu đầu của tập học đích. Checkpoint 128 mẫu dùng loss B và thống kê của phần chuỗi O4 có sẵn. Đây là phép đo khả năng tái sử dụng với lựa chọn nguồn có thông tin phụ. Nó chưa chứng minh một thuật toán online chỉ dùng 128 mẫu mỗi bước có thể tự tìm ra cùng nguồn. Các seed dùng chung một bộ support mỗi task. Các bảng chi tiết và quy tắc bootstrap nằm trong [quy trình tái lập](reproduce.md).

| Phạm vi | Backbone | Chỉ nguồn cũ | Có quyền chọn cả hai | Hiệu so với backbone, điểm % | Khoảng 95% có điều kiện |
|---|---:|---:|---:|---:|---:|
| 14 nhiệm vụ | 71,00 | 72,93 | 73,23 | +2,24 | [0,73 đến 3,66] |
| Bỏ Amazon | 72,86 | 74,18 | 74,51 | +1,66 | [0,18 đến 3,08] |
| Bỏ IMDb, Yelp, Amazon, SST-2 | 72,40 | 72,82 | 73,31 | +0,91 | [−0,88 đến 2,58] |

Hiệu được tính trước khi làm tròn. Nguồn cũ được chọn 26 trong 42 lượt. Xét trung bình từng task, tám task tăng, một giảm và năm không đổi. Riêng IMDb → Yelp tăng 8,51 điểm, Yelp → Amazon tăng 9,72 và Yelp → SST-2 tăng 3,82. Ba cặp này chiếm khoảng 70% tổng mức tăng ròng. Ngoài sentiment, MNLI → WiC tăng 4,17 và MNLI → RTE tăng 2,26, trong khi MNLI → MultiRC giảm 2,41. Không thể mô tả một nguồn là hữu ích chung cho mọi đích.

Có hai cách đọc thận trọng. Thứ nhất, [giữ cùng ba vị trí ứng viên](matched.csv) gồm hai vị trí gốc và một decoder cũ, thay nguồn cố định MNLI bằng nguồn đã chọn làm điểm tăng từ 71,44 lên 72,79%. Ngoài sentiment, thay đổi này là −0,25 điểm. Số ứng viên lúc fit head bằng nhau nhưng chi phí tìm tên nguồn ban đầu khác nhau. Thứ hai, với chính bốn vị trí đã fit, nếu biết đáp án đánh giá để chọn vị trí tốt nhất từng task và seed, điểm đạt 74,28%. Khoảng cách từ 73,23% chỉ còn 1,04 điểm theo số chưa làm tròn. Đây là dư địa của khâu chọn vị trí trong tập này. Chưa đo trần chọn nguồn từ toàn kho.

Một phép kiểm tra riêng dùng ridge với cùng quy tắc chọn theo lỗi leave-one-out ở 32, 64, 128 mẫu. Mức tăng tương ứng là 2,48, 2,32 và 2,10 điểm. Bỏ sentiment, ba số còn 0,45, 0,44 và 0,95. Có tín hiệu ở nhiều ngân sách, nhưng chưa biết hệ tiết kiệm bao nhiêu nhãn. Các tập nhỏ là tiền tố của cùng tập 128 và chính 32 mẫu đầu từng tham gia chọn tên nguồn.

## 5. Cặp phản chứng tiềm năng cho quyết định chỉ nhìn nhiệm vụ hiện tại

Tôi kiểm tra hậu nghiệm một chuỗi cụ thể. Trước Yelp đã có IMDb. Cả hai LoRA đều học 128 mẫu. Tôi cố định vị trí đọc ở decoder, bỏ đầu ra từ vựng cũ và học một head mới cho từng đích. Với Yelp, LoRA Yelp đã thấy 128 nhãn đó, còn LoRA IMDb chỉ tiếp xúc với các nhãn này qua head. Với Amazon và SST-2, cả hai LoRA đều là nguồn cũ. [So sánh cùng decoder](decoder.csv) cho kết quả sau.

| Đích | Đọc từ IMDb | Đọc từ Yelp | Yelp trừ IMDb, điểm % | Khoảng 95% có điều kiện |
|---|---:|---:|---:|---:|
| Yelp | 59,03 | 58,51 | −0,52 | [−7,64 đến 6,77] |
| Amazon | 50,69 | 56,60 | +5,90 | [−0,52 đến 12,33] |
| SST-2 | 92,88 | 92,36 | −0,52 | [−4,17 đến 3,12] |

Yelp hơn IMDb trên Amazon ở cả ba seed, lần lượt 7,29, 3,13 và 7,29 điểm. Khoảng bất định khi lấy lại cả mẫu đánh giá vẫn chứa 0. Đặc biệt, khi cho chọn encoder hoặc decoder, [điểm trên chính Yelp](own.csv) là 56,94% nếu có IMDb và backbone, so với 58,51% khi học và đọc lại LoRA Yelp. Dấu đã đổi. Chưa thể kết luận hai cách tương đương hay một quy tắc hợp lý chắc chắn sẽ bỏ Yelp.

Phép thử gần quyết định thực tế hơn là [giữ nguyên quyền dùng IMDb rồi bổ sung Yelp](fork.csv). Trên Amazon, điểm tăng từ 50,69 lên 54,17%, tức +3,47 điểm. Trên SST-2, điểm giảm từ 93,23 xuống 92,36%, tức −0,87 điểm. Ở seed 7 trên Amazon, NLL của IMDb nhỉnh hơn trên các fold nên bộ chọn bỏ qua Yelp dù Yelp có EM đánh giá cao hơn 7,29 điểm. Giá trị của nguồn nếu sử dụng, lợi ích của việc cho phép chọn nguồn đó và lợi ích của một chính sách lưu nguồn cả chuỗi là ba đại lượng khác nhau. Mới đo hai đại lượng đầu trên một phần nhỏ lịch sử.

## 6. Khoảng trống và hướng sửa

Kết quả đủ mạnh để ưu tiên nghiên cứu **giá trị bổ sung của một biểu diễn đã học đối với việc học các nhiệm vụ sau**. Phần được hỗ trợ rõ hơn là một số nguồn cũ giúp học lại đầu ra vượt cách đọc mạnh từ backbone. Phần mới và rủi ro hơn là lợi ích cục bộ ở thời điểm tạo LoRA có thể xếp sai giá trị của nó đối với tương lai. Cặp IMDb và Yelp là lý do để kiểm tra giả thuyết ấy. Nó chưa phải bằng chứng xác nhận.

Cơ chế đáng thử đầu tiên là độ chi tiết của tín hiệu giám sát. Hai nguồn cùng phân loại cảm xúc nhưng Yelp phân biệt năm mức còn IMDb chỉ có hai mức. Những phân biệt trong cùng một cực cảm xúc có thể giúp Amazon và ít có ích cho SST-2. Miền văn bản, cách huấn luyện và cách chọn vị trí cũng có thể giải thích kết quả. [Thiết kế kiểm định và phương pháp có điều kiện](next.md) dùng cùng văn bản nguồn, can thiệp trực tiếp lên nhãn, giữ lịch sử cố định và kiểm tra ngoài sentiment trước khi đề xuất cách học LoRA để dùng lại.

Trong bản sửa, chuyển từ “mỗi task một LoRA” sang “mỗi task một đường suy luận được bảo toàn”. [Vai trò của routing](routing.md) là truy xuất đúng đường đó khi không có ID. Một LoRA có thể phục vụ nhiều head. Việc thêm một biểu diễn vào kho để học về sau và việc thêm một địa chỉ suy luận trở thành hai thao tác độc lập. Đóng góp chính cần được chứng minh bằng việc tăng hiệu quả học ở cùng ngân sách, rồi kiểm tra lợi ích ấy còn bao nhiêu khi bỏ ID. Nếu không chứng minh được tác dụng tích lũy của các nguồn đến sau, nên giới hạn kết luận ở chuyển giao có chọn lọc giữa một số nhiệm vụ.

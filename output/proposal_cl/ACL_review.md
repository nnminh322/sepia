# Phản biện học thuật về chuyển giao giữa các nhánh LoRA cô lập

[Bản thảo được đánh giá](Ke_thua_LoRA.md) · [Nhận xét nội bộ trước đó](Phan_bien_noi_bo.md)

## 1. Khuyến nghị của reviewer

Tôi đề nghị **sửa lớn và gửi lại**. Theo [thang đánh giá của ACL Rolling Review](https://aclrollingreview.org/reviewform), điểm mô phỏng của tôi là **Soundness 2/5, Excitement 3/5, Overall 2/5, Confidence 4/5**. Tôi đánh giá chất lượng đề xuất trước khi triển khai, tạm gác việc bản thảo chủ đích chưa có phần thực nghiệm. Ngay cả khi bảng kết quả sau này cho thấy điểm cuối chuỗi cao hơn, thiết kế hiện tại vẫn có thể không trả lời được câu hỏi khoa học mà tác giả đặt ra.

Điểm mạnh nhất là tác giả phân biệt được ba việc thường bị đánh đồng. Một hệ thống có thể duy trì câu trả lời cũ, học tốt nhiệm vụ hiện tại và để lại thông tin hữu ích cho tương lai ở ba mức độ khác nhau. Giữ nguyên đường suy luận cũ trong khi thay đổi thông tin mà lần học tiếp theo được đọc là một can thiệp có ý nghĩa. Tôi cũng đánh giá cao việc tác giả cho phép phương án học riêng tự chọn mọi hướng, kể cả khi chúng tình cờ trùng với lịch sử.

Vấn đề trung tâm nằm ở bước chuyển từ câu hỏi sang đối tượng đo. **Bài muốn xác định giá trị tương lai của thông tin bị bỏ qua khi học một nhiệm vụ. Thuật toán lại lưu vô điều kiện các hướng mạnh nhất của gradient ban đầu trên một nửa dữ liệu.** Hai đối tượng này chỉ trùng nhau trong những điều kiện chưa được chỉ ra. Hơn nữa, đối chứng được đề xuất để nối chúng có thể cùng lúc thêm thông tin này và xóa thông tin khác.

## 2. Chuỗi lập luận đứt ở đâu?

| Bước trong bản thảo | Kết luận có thể bảo vệ | Khoảng cách tới bước tiếp theo |
|---|---|---|
| §1 → §2. Cô lập tham số | Gọi đúng đường suy luận đã đóng băng bảo toàn hành vi của đường đó. | Điều này chưa cho biết các lần định tuyến sai sẽ gây thiệt hại đáng kể ở đâu. |
| §2 → §3. Nghiên cứu trước | Độ chính xác của nguồn khi dùng trực tiếp và lợi ích sau thích nghi có thể khác nhau. | Nhiều phương pháp đã dùng lại một phần cập nhật. Cần chỉ ra chính sách cụ thể nào bỏ mất thông tin có ích. |
| §3 → §4. Bằng chứng | Chất lượng cuối chuỗi, mức quên và khả năng học mới phải được báo cáo riêng. | Các bảng tổng hợp chưa định vị nguyên nhân ở cách ghi bộ nhớ hay cách chọn hướng. |
| §4.2 → §7.3. Đối tượng chuyển giao | Có thể giữ phép chiếu đầu vào và học lại phép biến đổi đầu ra. | Hướng trong nhánh đã học và hướng kỳ dị của gradient tại mô hình nền được tạo ra ở hai thời điểm khác nhau. |
| §4.3 → §7.6. Ghi bộ nhớ | Một nhánh dùng lại nhiều hướng có thể bổ sung ít chiều độc lập. | Số chiều tăng thêm chưa đo được tín hiệu có ích. Ghi phương án học riêng có thể thay thế một phần thông tin mà nhánh đã dùng. |
| §7.5 → §7.6. Chọn cách học | Điểm đề xuất ước lượng thay đổi loss trên một phần dữ liệu sau một bước nhỏ. | Phương án thắng có thể thua sau khi học trên toàn bộ dữ liệu, ngay với hàm mất mát lồi đơn giản. |
| §8 → §9. Suy luận và chuyển giao | Có thể đo phần lợi ích bị mất khi các yêu cầu đổi nhánh. | Thiết kế không tác động đến quyết định của router. Tác động lên chất lượng khi gọi nhầm cần được đo riêng. |

Lỗ hổng quan trọng nhất của phần motivation là thiếu một tác nhân cụ thể. Trong nhóm công trình được trích dẫn, phương pháp nào chỉ giữ không gian mà nhánh cuối đã dùng, tái sử dụng đủ nhiều để mất nguồn thông tin mới, rồi vì chính điều đó học kém một nhiệm vụ sau? Giới hạn hạng ở §8.2 chứng minh điều có thể xảy ra trong một họ thiết kế. Nếu chưa xác định được một phương pháp thực gặp hiện tượng này, hãy trình bày nó như giả thuyết nghiên cứu về chính sách ghi, tránh mô tả nó như nguyên nhân đã biết của chuyển giao yếu trong tài liệu.

## 3. Phản biện chính

### 3.1. Trục forgetting đã có tiền lệ rất gần

[GeoRoute, §3.1–3.2 và §4.3–4.5](https://arxiv.org/html/2612.34486v1) đã dùng trạng thái ẩn của backbone đóng băng, tâm và không gian con từng nhiệm vụ, quy tắc phần dư và các điểm cũ bất biến. Bản thảo đó còn tách quên do định tuyến khỏi quên bên trong expert dùng chung. Với mỗi nhiệm vụ một expert, tác giả xác định trường hợp RTE giành đầu vào của MNLI và định lượng thiệt hại. Đây là tiền lệ trực tiếp cho cả phương pháp lẫn cách giải thích ở §8.1. GeoRoute là bản thảo gần thời điểm viết, nên cần phân biệt sự trùng lặp về nội dung với nghĩa vụ trích dẫn tại một kỳ nộp cụ thể.

Đặt chênh lệch bằng điểm khi cấp đúng ID trừ điểm thực thì Mệnh đề 1 theo ngay từ việc điểm khi cấp đúng ID là hằng số. Đẳng thức đúng và hữu ích để kiểm tra số liệu. Tôi không xem nó là một kết quả lý thuyết đủ sức gánh một đóng góp độc lập. Khi giữ nguyên dữ liệu, router và các quy tắc xử lý hòa, mọi phương án chuyển giao trong bài chuyển đúng cùng những yêu cầu sang cùng các nhánh. Thuật toán có thể thay đổi hậu quả của một lần chọn sai qua nội dung nhánh, nhưng không làm giảm số lần chọn sai.

Phần đáng giữ nằm ở Phụ lục B. Giả sử lợi ích của việc đọc lịch sử tập trung ở các câu khó mà hai nhiệm vụ cùng có thể nhận. Chỉ một ít lỗi định tuyến cũng có thể xóa phần lớn mức tăng. Với điểm tính trung bình theo câu, hãy so tỷ lệ câu bị chuyển khỏi nhánh đích trong nhóm câu **học riêng sai, học với lịch sử đúng** với tỷ lệ trên toàn tập. Báo riêng nhóm đổi từ đúng thành sai và phần bù do nhánh khác trả lời đúng. Tính từ lúc vừa học để tách lỗi có sẵn khỏi lỗi phát sinh về sau. Với điểm tính trên cả tập, giữ phép thay nhánh và chấm lại theo giao thức gốc. Nếu không có tổn thất đáng kể, kết quả vẫn hữu ích để xác nhận rằng cơ chế học mới giữ được lợi thế khi bỏ ID.

### 3.2. Bằng chứng trung tâm ở Bảng 1 cần hạ mức diễn giải

Tôi đã đối chiếu [PFD, §4.1 và Bảng 3, trang 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/cheng25j/cheng25j.pdf#page=6). Bản thảo chép đúng số. Tuy nhiên, hàng SAPT-LoRA được chọn là biến thể có sử dụng thông tin mà PFD xếp vào nhóm IL. Bảng gốc có hai hàng SAPT-LoRA. Phải ghi rõ biến thể. Nhãn IL là quy ước của PFD, không tự động đồng nghĩa với việc nhìn thấy tập kiểm tra.

Có một vấn đề độc lập với tên hàng. Nếu cùng một ma trận điểm được dùng cho AP, FWT và BWT, cùng 15 nhiệm vụ và một mốc LoRA học riêng như định nghĩa trong bài gốc, trung bình của mốc đó phải bằng

$$
\overline{A}_{\mathrm{riêng}} = \mathrm{AP} - \mathrm{FWT} - \frac{14}{15}\mathrm{BWT}.
$$

Có thể suy ra đẳng thức này trực tiếp từ các định nghĩa. AP lấy trung bình cột điểm cuối, FWT đối chiếu đường chéo với học riêng, còn BWT lấy thay đổi từ đường chéo đến cuối trên 14 nhiệm vụ đầu. Nhiệm vụ cuối đóng góp bằng 0 vào thay đổi đó.

| Long Sequence, LLaMA-2-13B | AP | FWT | BWT | Mốc học riêng suy ngược |
|---|---:|---:|---:|---:|
| SAPT-LoRA có IL theo PFD | 82,32 | +0,78 | −1,57 | 83,01 |
| PFD-L2 | 84,75 | −0,98 | −0,34 | 86,05 |

Khoảng cách khoảng 3,04 điểm vượt xa sai số làm tròn. Có thể tác giả sử dụng các lần đánh giá, mốc hoặc quy ước tổng hợp khác nhau. Bảng công bố chưa đủ để xác định lý do. Không nên từ đây kết luận bài gốc tính sai, cũng không nên dùng chênh lệch FWT giữa hai hàng để định lượng tác dụng của một thành phần. Lập luận chắc hơn nhiều là một hệ gồm các nhánh học độc lập, luôn được gọi đúng, có thể đạt mức quên bằng 0 và chuyển giao bằng 0 theo định nghĩa của chính proposal. Bằng chứng thực nghiệm cần bổ sung là nguyên nhân làm chuyển giao bị hạn chế trong hệ có chủ đích dùng lịch sử.

### 3.3. Mô hình kế thừa điều gì nếu có thể bỏ toàn bộ quá trình huấn luyện expert cũ?

Hãy giữ nguyên dữ liệu nguồn, cách chia mẫu và các bản ghi tại backbone. Sau đó đặt tất cả ma trận đầu ra của các LoRA nguồn về 0, hoặc bỏ qua hoàn toàn việc tối ưu chúng sau khi đã ghi. Với cùng dữ liệu đích, thuật toán vẫn dựng đúng cùng các phương án, chọn cùng mức kế thừa và học cùng nhánh đích. Đây là hệ quả trực tiếp của §7.3–7.6 nếu giữ nguyên hạt giống và thứ tự mẫu tại đích. Hành vi trả lời nhiệm vụ cũ tất nhiên sẽ khác. Phép suy luận này chỉ xét quá trình học nhánh mới.

Như vậy, nguồn chuyển giao chính xác là **thống kê có giám sát của dữ liệu cũ tại một mô hình tham chiếu chung**. Đó là một hình thức chuyển giao hợp lệ trong học liên tục. Nhưng hiệu quả trên nhiệm vụ mới không thể được quy cho những năng lực mà việc huấn luyện expert đã tạo ra sau thời điểm ghi. Tên bài và ví dụ “đọc lại đặc trưng của nhánh cũ” dễ dẫn độc giả tới cách hiểu đó.

Ngay trong ví dụ Yelp, một hướng phân biệt tinh tế giữa các mẫu cùng cực cảm xúc có thể biến mất trước khi ghi. Nếu hai nhóm tạo gradient $(1,b)$ và $(1,-b)$ với tần suất bằng nhau thì gradient trung bình chỉ còn $(1,0)$, bất kể độ lớn của $b$. Lấy các hướng kỳ dị của gradient trung bình ưu tiên hiệu chỉnh có dấu nhất quán. Nó không thu lại mọi hướng mà các nhóm ví dụ riêng lẻ cần. Tình huống này tự nó chưa chứng minh hướng thứ hai hữu ích. Nó chỉ ra rằng chính sách ghi không bảo đảm giữ được loại thông tin dùng để tạo động cơ trong §3.

Khoảng cách này đặc biệt quan trọng với [kết quả O4 của dự án](../acquisition/README.md#L35). Phép đo trên T5-Large đọc trạng thái của mô hình đã bật LoRA nguồn rồi fit đầu phân loại. Nó dùng ID và nguồn được chọn với thông tin bổ sung. Lợi ích ngoài nhóm cảm xúc còn 0,91 điểm với khoảng bất định có điều kiện từ −0,88 tới 2,58. Proposal dùng LLM tự hồi quy, đóng băng đầu sinh và lấy gradient trước thích nghi. Thay cả đối tượng đọc, vị trí đọc và cách dùng nhãn khiến bằng chứng cũ chỉ đủ để đặt câu hỏi. Đối chứng gần nhất là giữ nguyên thuật toán bên đích rồi thay dữ liệu ghi bằng không gian **cập nhật thực sự đã học**, các hướng gradient ban đầu và các hướng đặc trưng chưa dùng nhãn, với cùng số chiều hữu hiệu.

### 3.4. Tiêu chuẩn chọn hướng có thể ưu tiên nhầm phương án ngay trên một bài toán lồi

Điểm ở §7.5 có diễn giải bậc nhất đúng. Vấn đề là bài dùng nó để cố định không gian cho cả quá trình tối ưu. Xét một hàng trọng số hai chiều, hạng một, bộ nhớ chứa trục thứ nhất. Hai phần dữ liệu có loss dạng bình phương với cùng Hessian đơn vị. Cụ thể, với $R$ là S hoặc Q, đặt $L_R(w)=\tfrac12\lVert w+g_R\rVert^2$. Đặt hai gradient tại gốc bằng $g_S=(1,2)$ và $g_Q=(1,-1/4)$.

| Phương án | Hướng cho phép | Điểm một bước trên Q | Mức giảm loss tối ưu trên toàn tập |
|---|---|---:|---:|
| Học riêng | $(1,2)/\sqrt{5}$ | 0,50 | 0,75625 |
| Mượn lịch sử | $(1,0)$ | 1,00 | 0,50000 |

Cả hai điểm đều dương. Thuật toán chọn lịch sử. Khi hai nửa có trọng số bằng nhau, gradient chung tại gốc là $(1,7/8)$. Trên một hướng đơn vị, mức giảm loss tối ưu bằng nửa bình phương hình chiếu của gradient chung lên hướng đó. Thay số cho kết quả ở cột cuối. Có thể lấy chính loss trung bình này làm rủi ro tổng thể khi hai loại ví dụ xuất hiện đều nhau.

Phản ví dụ này tách được nguyên nhân đảo thứ hạng. Không cần mạng sâu, độ cong khác nhau giữa các hướng, AdamW hay chênh lệch giữa loss và accuracy. Chỉ cần đổi từ **học trên S, chấm trên Q** sang **học trên cả hai**. Bản thảo đã thừa nhận không có bảo đảm sau hội tụ. Điều còn thiếu là bằng chứng rằng trong chế độ dự định công bố, tiêu chí này dự báo đúng dấu lợi ích với tần suất và độ lớn đủ để đáng dùng.

Một cách đọc khác cho thấy đối chứng còn thiếu. Đặt $M=(G_S+G_Q)/2$ và $D=(G_S-G_Q)/2$. Với mỗi phép chiếu, điểm bằng

$$
J(V)=\lVert MV\rVert_F^2-\lVert DV\rVert_F^2.
$$

Điểm thưởng tín hiệu trung bình lớn và phạt sự bất đồng giữa hai nửa. Cả hai đều tính từ đích. Lịch sử chỉ giới hạn các ứng viên được xét. Khi hai gradient trùng nhau, học riêng thắng hoặc hòa. Khi khác nhau, bất đồng có thể phản ánh nhiễu, cũng có thể phản ánh nhóm ví dụ hiếm có giá trị thực. Vì vậy cần đối chiếu với cách tìm hướng ổn định chỉ dùng đích. Một đối chứng giải tích chọn các vector riêng ứng với $r$ trị riêng lớn nhất của $M^\top M-D^\top D$. Nó đạt điểm J trên tập chọn ít nhất bằng mọi ứng viên cùng hạng. Điều này không bảo đảm nó thắng trên dữ liệu mới. So sánh chất lượng sau học trên tập độc lập mới cho biết lịch sử có tạo ra thiên lệch hữu ích hay không. Đối chứng này dùng Q để dựng hướng, nên phải công khai quyền truy cập đó và giữ cả đối chứng từ gradient gộp ở §9.1.

### 3.5. Đối chứng ghi bộ nhớ chưa cô lập được giá trị của hướng bị bỏ qua

Có hai vấn đề riêng biệt.

**Thứ nhất, lưu phương án học riêng có thể vừa thêm vừa loại bỏ hướng.** Sau khi chọn một số hướng cũ, thuật toán tính lại SVD trên phần dư. Các hướng bổ sung của nhánh thắng không nhất thiết thuộc tổng của bộ nhớ cũ và phương án học riêng. Vì vậy hai kho sau khi ghi có thể khác nhau về thành phần ngay khi bằng số chiều. Hiệu số giữa hai chính sách có giá trị để lựa chọn chính sách. Nó chưa đo riêng giá trị của thông tin bị bỏ qua. Phụ lục dưới đây đưa ra một trường hợp hoàn toàn tuân thủ bộ chọn ở §7.5.

Phép can thiệp trực tiếp hơn là giữ cùng kho cũ và cùng không gian nhánh đã dùng trong cả hai điều kiện. Ở một bên, bổ sung phần của phương án học riêng nằm ngoài kho chung này. Bên kia, bổ sung đúng số chiều mới bằng hướng đối chứng cùng chi phí. So thêm với việc không bổ sung gì. Đóng băng nhánh suy luận hiện tại và đo trên nhiệm vụ tương lai đầu tiên đủ điều kiện, sau đó mới đo hiệu ứng tích lũy qua cả chuỗi. Đây là đối chứng chẩn đoán cho cơ chế, tách khỏi so sánh hai chính sách triển khai gốc.

**Thứ hai, phép ghi xóa độ mạnh của bằng chứng.** Giả sử kho ban đầu chỉ có trục thứ nhất. Một nhiệm vụ có hai gradient $(1,\varepsilon,0)$ và $(1,-\varepsilon,0)$. Với hạng một và mọi $\varepsilon$ dương đủ nhỏ trong số học chính xác, học riêng đạt $1-\varepsilon^2$ còn dùng trục cũ đạt 1. Hệ chọn trục cũ. Bản ghi mới vẫn mở rộng kho để chứa toàn bộ trục thứ hai, dù tín hiệu theo trục ấy nhỏ tùy ý và đảo dấu giữa hai nửa. Nếu tín hiệu nhỏ đó nằm ở trục thứ ba, kho lại mở rộng theo trục thứ ba. Phép trực chuẩn hóa giữ khả năng truy cập hướng ấy về sau nhưng xóa thông tin về độ mạnh ban đầu. Nhiệm vụ sau vẫn có thể từ chối nó. Đây là rủi ro về nội dung kho, không phải bằng chứng rằng hiệu năng chắc chắn giảm.

Một hệ quả thực hành là khi gradient thiếu hạng, các trục được điền cho đủ kích thước ở §7.4 có thể lọt vào bộ nhớ như hướng có giám sát. Cần phân biệt kích thước ma trận dành cho huấn luyện với số hướng có bằng chứng để ghi. Cần báo cáo độ ổn định của phần mới qua hai nửa dữ liệu và độ nhạy với ngưỡng hạng số. Chưa có cơ sở để thêm một bộ lọc phức tạp trước khi biết vấn đề này xảy ra ở quy mô nào.

## 4. Novelty còn lại sau khi đối chiếu prior work

| Thành phần | Tiền lệ gần | Đánh giá |
|---|---|---|
| Định tuyến và quy nguyên nhân quên | [GeoRoute](https://arxiv.org/html/2612.34486v1) | Trùng rất sát. Phép thay nhánh nhằm đo phần chuyển giao còn sử dụng được có giá trị chẩn đoán. |
| Cố định phép chiếu xuống, học phép chiếu lên | [LoRA-FA](https://arxiv.org/abs/2308.03303), [LoDA](https://proceedings.mlr.press/v306/he26f.html) | Đã có. LoDA còn phân chia các hướng chung và riêng theo năng lượng đặc trưng, sau đó hiệu chỉnh và tích hợp cập nhật. |
| Đọc một phần cấu trúc cũ khi học mới | [TRGP](https://arxiv.org/abs/2202.02931), [READ](https://arxiv.org/abs/2609.31600) | TRGP đánh giá liên hệ qua chiếu gradient. READ đọc không gian đầu vào của adapter đã học trong bài toán hợp nhất. READ khác thiết lập và đặc biệt khác nguồn thông tin của proposal. |
| Lưu cơ sở qua nhiều lần học | [GPM](https://arxiv.org/abs/2103.09762), [LoDA](https://arxiv.org/html/2603.00191v1), [SABER](https://arxiv.org/html/2606.01379v2) | GPM lấy cơ sở từ activation để bảo vệ. LoDA có thống kê dữ liệu cũ tích lũy tách khỏi trọng số. SABER dùng không gian gradient của prompt để đánh giá tương quan và chuyển giao ngược. Tách bộ nhớ khỏi trọng số nói chung là tuyên bố quá rộng. |
| Tạo không gian LoRA từ gradient ban đầu | [LoRA-GA](https://arxiv.org/abs/2407.05000), [LoRA-One](https://proceedings.mlr.press/v267/zhang25ax.html), [SLICE](https://arxiv.org/abs/2605.12752) | Có tiền lệ rõ. SLICE dùng dữ liệu phát lại. Kết quả về gradient đầu của chính một nhiệm vụ chưa bảo đảm ích lợi cho nhiệm vụ khác. |
| Đánh giá ứng viên bằng một bước trên phần dữ liệu khác | [Ren và cộng sự](https://proceedings.mlr.press/v80/ren18a.html) | Nguyên lý có trước trong bài toán học trọng số mẫu. Điểm khác ở đây là biến được chọn, số chiều ưu tiên lấy từ lịch sử trong một cập nhật cùng hạng. |
| Giá trị tương lai của phần dư thừa hiện tại | [LiteLoRA, Phụ lục A.1](https://arxiv.org/pdf/2606.28117#page=6) | Tác giả đã nêu giả định rằng adapter bị loại không cần thiết về sau. Họ chưa giải quyết chính xác câu hỏi về phần bổ sung từ gradient tại backbone chung trong thiết kế đang xét. |

Tôi chưa thấy trong các công trình đã kiểm tra một phương pháp trùng toàn bộ quy tắc **chọn mức sử dụng lịch sử bằng dữ liệu đích tách đôi, sau đó luôn ghi phương án học độc lập tại cùng backbone dù phương án đó không được triển khai**. Đây là phần khác biệt thuật toán có thể nêu một cách trung thực. Nhận định này không xác lập quyền ưu tiên tuyệt đối. Cũng cần phân biệt công trình đã xuất bản với các bản thảo gần thời điểm nộp.

Về giá trị khoa học, kết quả có sức nặng hơn sẽ là phát hiện rằng trong những điều kiện xác định, một nhiệm vụ để lại tín hiệu giúp học đích sau ngay cả khi nó không cần dùng tín hiệu ấy để đạt chất lượng hiện tại. Để chứng minh, cần chỉ ra phần **vắng mặt trong kho đang có**, phần **vắng mặt cả trong nhánh đã dùng**, và lợi ích khi cấp riêng phần ấy cho đích sau. Nếu chỉ phương án ghi độc lập tốt hơn, có thể báo cáo kết quả về chính sách ghi. Kết luận về cơ chế cần phép can thiệp mạnh hơn ở §3.5.

## 5. Những giả định cần được kiểm tra trước khi mở rộng

**Giám sát nguồn có đóng góp gì ngoài quy ước đáp án?** Với phép chiếu tuyến tính, gradient trung bình là tổng các tích giữa tín hiệu lỗi ngược và trạng thái đầu vào. Một thành phần lớn có thể đến từ từ nhãn, token kết thúc hoặc phần khuôn lệnh lặp lại. Teacher forcing còn khiến trạng thái về sau chứa tiền tố đáp án thật. Hai nửa có cùng khuôn lệnh vẫn có thể rất đồng thuận về các yếu tố này. Cần phân biệt học quy ước đầu ra, vốn có thể hữu ích, với học quan hệ giữa nội dung và đáp án. Giữ nguyên benchmark chính. Chỉ thay ghép cặp nguồn khi tính bản ghi chẩn đoán, đối chiếu thêm với cơ sở từ đặc trưng cùng nguồn và báo theo nhóm nhiệm vụ dùng chung hoặc khác định dạng đầu ra. Hoán vị phá cả độ khó dự đoán lẫn quan hệ đầu vào–đầu ra, nên một đối chứng đơn lẻ chưa định danh được cơ chế.

**Chuyển giao và điều chuẩn có loại trừ nhau không?** Một ràng buộc học từ nguồn có thể giúp đích chính vì nó điều chuẩn được ước lượng khi ít mẫu. Để chứng minh giá trị riêng của lịch sử, cần hỏi ràng buộc đó có tốt hơn ràng buộc không dùng lịch sử nhưng tương đương về hạng, thông tin đích và số lựa chọn hay không. Nếu có, cần tách tiếp giá trị của nội dung nguồn khỏi giá trị tăng thêm của nhãn nguồn. Một bộ nhớ ngẫu nhiên đẳng hướng không khớp với tính dị hướng vốn có của backbone, nên chỉ thắng đối chứng ngẫu nhiên vẫn chưa đủ để quy công cho giám sát nguồn.

**Tại sao chỉ tìm một k chung?** Các tầng và các phép chiếu truy vấn, giá trị có thể cần mức dùng lại khác nhau. Tổng điểm có thể bị chi phối bởi vài ma trận có gradient lớn. Một k chung là giả định tiết kiệm hợp lý để bắt đầu. Hãy công bố đóng góp của từng tầng, độ ổn định khi đổi S và Q, và phần chồng lấn thực với H. Vì phần dư được phép nằm trong H, k không phải số chiều lịch sử thực dùng. Khi giá trị kỳ dị sát nhau, kích thước không gian và hướng cụ thể có độ ổn định khác nhau.

**Đối chứng có thật sự chỉ thay đổi một biến?** Nếu $J(0)\leq 0$ nhưng $J(k)>0$, chính sách chọn lịch sử thực hiện bước SGD mở đầu, còn bản chỉ dùng học riêng có thể bỏ bước đó. Cần quy định rõ so sánh cả hai có cùng bước hoặc cả hai cùng bỏ bước, ngoài so sánh thuật toán đầy đủ. Q được dùng lại để huấn luyện là hợp lệ khi còn tập kiểm tra độc lập. Tuy nhiên, Q đã tham gia chọn phương án, nên không thể dùng điểm của ứng viên thắng trên Q làm bằng chứng ngoài mẫu cho bộ chọn.

**Tích lũy và chi phí được đo ở đâu?** Bài duy trì một LoRA mỗi nhiệm vụ, một bộ định tuyến mở rộng và kho chuyển giao bổ sung. Với ma trận vuông, nếu mỗi lần ghi thêm r hướng độc lập ở cùng độ chính xác số, riêng kho chuyển giao tốn thêm xấp xỉ 50% dung lượng của hai thừa số LoRA trước khi bão hòa. Không chạy qua từng expert cũ là ưu điểm thật. Chi phí còn gồm gradient đầy đủ tại các phép chiếu được chọn, phân rã phần dư nhiều lần và đọc lại prompt lúc suy luận. Khi H phủ hết không gian đầu vào, bản thảo chủ động quay về học riêng. Do đó thêm nhiệm vụ có thể làm mất tính chọn lọc. Cần so với một kho cùng dung lượng, nguồn đầu tiên và nguồn gần nhất, phân biệt tăng số chiều với tăng khả năng học.

**Tổng quát tới quần thể nào?** [TRACE](https://arxiv.org/abs/2310.06762), [Long Sequence](https://arxiv.org/abs/2301.12314) và [SuperNI theo giao thức SAPT](https://aclanthology.org/2024.acl-long.625/) phù hợp với phạm vi đã đặt. Một chuỗi nhiều câu kiểm tra vẫn có thể chỉ chứa vài cơ hội chuyển giao độc lập. Không dùng số câu để suy ra độ chắc chắn về các cặp nhiệm vụ tương lai. Giữ nguyên thứ tự chuẩn, công bố hiệu theo từng đích và từng thứ tự, đánh dấu trường hợp mà chính sách ghi thực sự tạo hai kho khác nhau. Với lịch sử rỗng, lần ghi đầu giống nhau. Khác biệt do cách ghi ở nhiệm vụ thứ hai sớm nhất chỉ đo được ở nhiệm vụ thứ ba. Báo cả hiệu toàn chuỗi và hiệu có điều kiện trên những lần hai chính sách khác nhau, xác định điều kiện trước khi xem điểm đích.

## 6. Những kết quả nào sẽ khiến tôi đổi đánh giá?

Tôi sẽ ưu tiên ba câu hỏi dưới đây theo thứ tự. Không cần thêm kiến trúc trước khi trả lời chúng.

**Có thông tin hữu dụng trong phần mà nhánh hiện tại không lưu không?** Trên cùng lịch sử thật, giữ nguyên nhánh hiện tại và thay riêng phần bổ sung vào bộ nhớ như §3.5. Kiểm tra cả khi đích khác định dạng đầu ra. Nếu phần này không tốt hơn hướng đối chứng cùng chiều, nên rút tuyên bố về tích lũy thông tin bị bỏ qua. Nếu ngay cả trường hợp thuận lợi nhất trong họ ứng viên cũng không giúp, thay bộ chọn sẽ không cứu được họ biểu diễn đó ở ngân sách đã xét.

**Khi có cơ hội, bộ chọn có tận dụng được không?** Trên một số đích đã ấn định trước, đối chiếu thứ hạng của J với mức tăng thực sau cùng lịch huấn luyện. So với học riêng từ toàn bộ dữ liệu, LoRA học cả hai thừa số, mức dùng lại cố định và bộ nhớ ngẫu nhiên. Nếu cần ước lượng dư địa bằng ứng viên tốt nhất, chỉ chọn bằng validation riêng trong phân tích chẩn đoán, rồi đánh giá trên test chưa dùng. Tách trường hợp có hướng tốt nhưng chọn sai khỏi trường hợp không có hướng tốt. Nếu chỉ tăng tốc những bước đầu, giới hạn đóng góp ở hiệu quả thích nghi theo ngân sách.

**Lợi ích đó còn khi người dùng không cấp ID không?** Đo khi vừa học và ở cuối chuỗi với cùng router, áp dụng phép thay riêng nhánh đích. Nếu lợi ích chỉ còn khi cấp ID, kết luận hợp lệ thu hẹp về cơ chế thích nghi. Nếu nó tồn tại khi tự định tuyến nhưng routing gần như hoàn hảo ngay từ đầu, bài có một đóng góp chính về chuyển giao cùng một ràng buộc duy trì đã được thỏa mãn.

**Phán quyết cuối.** Tôi sẽ giữ bài toán, bỏ tham vọng về một thuật toán định tuyến mới và ưu tiên xác minh giá trị của thông tin ngoài nhánh triển khai. Tôi sẽ thay tên tạm thành *Thông tin nào nên được giữ lại để học nhiệm vụ tiếp theo trong mô hình ngôn ngữ có tham số cô lập?* Cách đặt vấn đề này cho phép kết quả bác bỏ một chính sách ghi vẫn có ý nghĩa. Nó cũng tránh hứa hẹn việc kế thừa trọng số expert mà thuật toán không đọc.

## Phụ lục. Hai kho cùng số chiều vẫn có thể thay thế thông tin của nhau

Đây là phản ví dụ đại số cho cách diễn giải đối chứng ở §9.1, không phải kết quả chạy mô hình. Xét một phép chiếu bốn chiều, hạng hai, với các trục chuẩn $e_i$. Đặt $u=(e_1+e_3+e_4)/\sqrt{3}$ và $H=\mathrm{span}(u,e_2)$. Chọn $G_S=\mathrm{diag}(5,3,2,1)$ và $G_Q=\mathrm{diag}(5,1/2,2,1)$.

1. Khi $k=0$, hai hướng đầu là $e_1,e_2$. Điểm bằng $25+1,5=26,5$. Khi $k=2$, dùng cả H, điểm bằng $10+1,5=11,5$.
2. Khi $k=1$, thuật toán chọn $u$ từ H do năng lượng trên S bằng 10, lớn hơn 9 của $e_2$. Hướng dư dẫn đầu $v$ có năng lượng ít nhất 17,5 vì hướng khả thi $(2,0,-1,-1)/\sqrt{6}$ đã đạt mức này. Do $e_2$ là một hướng riêng có năng lượng 9, $v$ không có thành phần theo $e_2$. Trên các trục còn lại hai gradient giống nhau. Điểm của phương án này do đó ít nhất bằng $10+17,5=27,5$. Hệ chọn $k=1$.
3. Ghi phương án học riêng cho kho $\mathrm{span}(u,e_2,e_1)$. Mọi vector trong kho đó có tọa độ thứ ba bằng tọa độ thứ tư. Ghi nhánh đã dùng cho kho $\mathrm{span}(u,e_2,v)$. Nếu hai tọa độ đó của $v$ bằng nhau, do trực giao với $u$ và $e_2$, nó phải cùng phương với $(2,0,-1,-1)$. Nhưng nhân vector này với $G_S^\top G_S$ cho $(50,0,-4,-1)$. Chiếu bỏ $u$ trừ cùng một lượng ở tọa độ ba và bốn nên chúng vẫn khác nhau. Vector giả định không thể là hướng riêng dẫn đầu của phần dư.

Vậy hai kho đều có ba chiều nhưng khác nhau. Trộn thêm hướng ngẫu nhiên chỉ khi hai kho chênh lệch số chiều sẽ không phát hiện được sự thay thế trong ví dụ này. Mệnh đề 2 về giới hạn số chiều vẫn đúng.

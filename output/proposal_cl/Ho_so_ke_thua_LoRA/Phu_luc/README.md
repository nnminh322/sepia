# Phụ lục · Tìm lại chứng cứ

[Quay lại hồ sơ](../README.md) · [Cách tính lại bảng mới nhất](../08_Du_lieu_va_tai_lap.md)

Tài liệu cũ được giữ để có thể kiểm tra quá trình thay đổi giả thuyết. Chúng có thể đề xuất hướng đã bị loại sau đó. Các bản thảo, phản biện mô phỏng và báo cáo độc lập không phải kết quả xác nhận. Bảng thực nghiệm nên đọc cùng protocol của đúng đợt.

## Bản nộp và phản biện

- [Bài nộp SigRoute](submission/17901_SigRoute_Distributional_.pdf) · [Technical Supplement](submission/17901_SigRoute_Distributional__Technical%20Supplement.pdf) · [Review và quyết định](submission/sigroute_openreview_reviews.md) · [Đọc đối chiếu](output/sigroute/doc-va-doi-chieu.md)
- [Phương án resubmit ban đầu](output/resubmit/README.md) · [Đánh giá lại sau Mahalanobis](output/gap_audit/README.md) · [Phương án sửa cho ACL](output/acl_revision/revision.md) · [Ghi chú MSA](output/acl_revision/reading.md)
- [Bản thảo về kế thừa](output/proposal_cl/Ke_thua_LoRA.md) · [Phản biện nội bộ](output/proposal_cl/Phan_bien_noi_bo.md) · [Review mô phỏng](output/proposal_cl/ACL_review.md)
- [Đánh giá task representation](output/proposal_cl/Đánh%20giá%20hướng%20task%20representation%20cho%20routing.md) · [Phản biện lượt 2](output/proposal_cl/claude%20review/turn2/Danh_gia_phan_bien_identifiability.md) · [Phản biện lượt 3](output/proposal_cl/claude%20review/turn3/Contribution_1_da_du_vung_chua.md)

## Trục 1 · Chọn đường suy luận

- [Kiểm tra prompt](output/prompt_audit/README.md) · [Tách nguồn và yêu cầu](output/acl_revision/README.md) · [Nhận diện nhiệm vụ](output/identification/README.md) · [Đối chứng mở rộng](output/id_ext/README.md)
- [Hướng A](output/direction_a/method.md) · [Truy cập v1](output/access_v1/README.md) · [v2](output/access_v2/README.md) · [v3](output/access_v3/README.md)
- [Yêu cầu của người dùng](output/request_routing/README.md) · [Năm phép thử](output/request_routing/results.md) · [Phản biện về biểu diễn](output/representation_review/README.md)
- [Khảo sát benchmark](output/benchmark_audit/README.md) · [Phép đo trên intent và relation](output/routing_benchmarks/README.md) · [A–H, đối chứng J và FewRel](output/routing_ah/README.md)

## Trục 2 · Học từ các nhiệm vụ đã qua

- [Task mới, tri thức mới](output/knowledge_novelty/method.md) · [Tín hiệu chuyển giao](output/transfer_signal/README.md) · [Các công trình cô lập tham số](output/isolation_prior_work/README.md)
- [Forward KD](output/forward_kd/README.md) · [A–G](output/ag128/README.md) · [Tỷ lệ mẫu nhận KD](output/yelp_amazon/README.md) · [Yelp và backbone](output/amazon_teacher/README.md) · [Đối chứng hoán vị](output/amazon_teacher/placebo.md)
- [105 cặp O4](output/o4_direct/README.md) · [Bốn mức thích nghi](output/o4_readout/README.md) · [Thay bộ học](output/o4_readout/draws.md) · [O4 tuần tự](output/o4_sequential/README.md)
- [Đối chứng encoder và decoder](output/cl_axis/README.md) · [Quyết định giữ expert](output/acquisition/README.md) · [Pilot Yelp → SST-2](output/proposal_cl/lora_mechanism/README.md)

## Kiểm định mới nhất

- [Tóm tắt bốn cặp](output/proposal_cl/transfer4/README.md) · [Thiết kế](output/proposal_cl/transfer4/plan.md) · [Giao thức](output/proposal_cl/transfer4/protocol.md) · [Bổ sung sau thiết kế](output/proposal_cl/transfer4/addenda.md)
- [Bảng chi tiết](output/proposal_cl/transfer4/tables.md) · [64 + 64](output/proposal_cl/transfer4/probe.md) · [Lý thuyết](output/proposal_cl/transfer4/theory.md)
- [Mã huấn luyện](output/proposal_cl/transfer4/engine.py) · [Xáo nhãn nguồn](output/proposal_cl/transfer4/shuffle.py) · [Head](output/proposal_cl/transfer4/heads.py) · [Đổi đầu vào](output/proposal_cl/transfer4/cross.py) · [Đọc lại](output/proposal_cl/transfer4/probe.py) · [Phân tích](output/proposal_cl/transfer4/analysis.py)

Dữ liệu nặng chưa đóng gói gồm các kho checkpoint, cache đặc trưng, bản sao cũ future_paper và bộ dữ liệu thô. Đường dẫn tới kho lớn trong tài liệu lịch sử được giải thích bằng ghi chú trong thư mục tương ứng. Các báo cáo gốc trong dự án không bị chỉnh sửa.

Ảnh chụp trang OpenReview được chuyển thành bản đọc tĩnh trong bản sao, bỏ mã thực thi và các tài nguyên giao diện ngoài. Bản trích Markdown, hai PDF và thư mục transfer4 được giữ nguyên. Các nguồn ban đầu vẫn nằm trong dự án.

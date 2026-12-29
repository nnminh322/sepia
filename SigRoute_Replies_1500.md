# SigRoute rebuttal và khoảng giá trị happy case để lập kế hoạch


## Cách đọc các khoảng giá trị

**Đây là kịch bản thuận lợi để phân bổ thí nghiệm, không phải dự báo có xác suất hay kết quả đã chạy.** Các nhãn được đặt ngay trong từng ô để không lẫn với kết quả thật:

- **[P]**: số đã được báo trong paper/supplement. Chưa được xác nhận lại bằng raw logs ở lượt này.
- **[D]**: phép tính hoặc bound suy ra từ các số/giả thiết được nêu. Rounding của AP có thể làm endpoint lệch khoảng 0.01 pp.
- **[HC]**: giả thuyết thuận lợi do mình đặt để lập kế hoạch. Đây không phải confidence interval, không phải estimate đã được calibration và không phải tiêu chí điều chỉnh thí nghiệm đến khi đạt.
- **[?]**: không có đủ thông tin để đưa một numerical estimate có cơ sở. Dùng biến hoặc yêu cầu một phép đo thay vì điền số tùy tiện.

Scope chính là **T5-Large, Long Sequence O4, seed42, cùng rank-8 signature bank**. Không chuyển các khoảng này sang LLaMA, TRACE hoặc một expert bank khác. AP/FT/gap dùng **percentage points**; conditional regret và loss dùng thang **0–1**. ECE dùng thang 0–1; multiclass Brier là tổng squared class errors, không chia cho số classes.

Nguồn: [main paper](/Users/nnminh322/Desktop/personal/Continual/sepia/17901_SigRoute_Distributional_.pdf), [technical supplement](</Users/nnminh322/Desktop/personal/Continual/sepia/17901_SigRoute_Distributional__Technical Supplement.pdf>). D01 còn dùng dataset/scorer audit đã lưu trong [metric_audit.json](/Users/nnminh322/Desktop/sepia/output/rebuttal/metric_audit.json).

## Ràng buộc số học cần đọc trước khi chọn happy case

**1. Final oracle gap không thể lớn tùy ý.** Từ Table 9, 189 lỗi micro trên 70,861 mẫu tương ứng macro routing-error probability

$$q=\frac{1}{15}\sum_u\frac{e_u}{n_u}=0.00198156.$$

Với loss = 1−EM, mỗi regret nằm trong [-1,1], nên cùng router đó:

$$|AP_{oracle}-AP_{routed}|\le100q=0.19816\ \text{pp}.$$

Do đó Base routed AP=80.23 buộc oracle AP nằm khoảng **80.032–80.428**, không thể 81 hoặc 82 nếu các bank/router/splits thật sự giống mô tả. Full có oracle/routed AP=81.56/81.47, gap khoảng 0.09. Giảm oracle gap giải thích tối đa khoảng **0.108 pp** trong tổng **+1.24 pp**, tức khoảng **9%**. Phần tăng oracle competence tối thiểu khoảng **1.132 pp**. Rounding không thay đổi kết luận định tính này.

**Happy case hợp lý:** expert competence tăng rõ, đồng thời conditional misrouting cost giảm một phần. Không đặt kịch bản mà phần lớn +1.24 AP đến từ giảm final misrouting gap. Có thể kiểm tra cơ chế DR trên overlap subsets hoặc stage-wise captures, nhưng phải báo đúng phạm vi đó.

**2. Có một điểm AUDIT về FT, trước khi dùng nó làm bằng chứng mạnh.** Với frozen experts, immutable scores, tie-breaking cố định và deterministic decoding như Proposition 1, một sample được route đúng ở final cũng đã route đúng ở mọi stage kể từ khi task xuất hiện; output của nó không đổi. Vì vậy, mỗi task có forgetting không vượt final misrouting rate. Theo định nghĩa FT của main paper:

$$FT\le\frac{100}{T-1}\sum_{u<T}\frac{e_u}{n_u}.$$

O4 kết thúc bằng Yahoo, nên Table 9 cho upper bound khoảng **0.20855 pp**; O3 kết thúc bằng WiC cho khoảng **0.21231 pp**. **Table 15 lại báo O4 Base FT=0.43 và Geometry FT=0.27**, trong khi mô tả cùng fixed rank-8 router. Các số này cần đối chiếu raw stage matrix, router bank/version, splits, decoding và checkpoint provenance. Đây là **mâu thuẫn có điều kiện giữa các mô tả/số đang được báo**, chưa xác định được nguyên nhân ở code hay bảng. Không tự sửa thành số HC để làm chúng khớp nhau.

**3. Conditional regret theo hướng không xác định được từ error counts.** Các khoảng old→new/new→old bên dưới là giả thuyết yếu. Chúng phải cùng thỏa Eq.1 khi weighted theo từng task và direction. Với Full, pooled conditional regret theo macro error mass phải xấp xỉ **0.09/0.19816=0.454**. Không lấy độc lập mọi endpoint trong bảng rồi coi đó là một bộ kết quả nhất quán. Correct loss trong bảng là loss trên correctly routed examples với trọng số task-macro gốc, sau đó renormalize; không phải micro loss hay unweighted mean của các subset means.

**4. Timing chỉ có thể ước lượng có điều kiện.** Đặt B là E2E latency đo được tại T=15, f là phần signature-scoring trong B. Nếu giữ nguyên embedding/generation/switching và scoring tuyến tính theo T:

$$t(T)/B=1+(T/15-1)f.$$

Chọn happy-case **f=0.005–0.02** là một engineering assumption, không phải số từ paper. Nó cho T50/T15=1.012–1.047 và T100/T15=1.028–1.113. Ví dụ B=200 ms chỉ minh họa phép tính; paper không báo B=200 ms. Nếu loading adapters, CPU CDF, batching hoặc prompt length đổi, mô hình này không còn áp dụng.

## Mức độ tin cậy của các kịch bản mới

- **Có cơ sở mạnh:** số [P], equality metric có điều kiện, bounds AP/FT, memory tính từ số parameters và signature size.
- **Giả thuyết có anchor nhưng vẫn chưa được xác nhận:** EPI-style AP 81.10–81.40, Base/Geometry oracle-gap ranges, training-effect ranges quanh Table 15.
- **Rất yếu hoặc chỉ là budget mục tiêu:** semantic-router AP, teacher agreement, calibration, local gate controls và timing fraction. Paper không chứa đủ dữ liệu để suy ra các khoảng này; chúng chỉ làm rõ thế nào là một kết quả thuận lợi.
- **Không suy ra được absolute numbers:** actual classification-task accuracy, matched-resource external baseline scores, peak runtime memory, new-task absolute AP, và sample-level qualitative outputs.

Kết quả ngoài khoảng HC vẫn phải được báo. Ví dụ EPI đạt 81.45–81.60 có thể làm yếu claim về router nhưng không tự phủ nhận training contribution; prompt LLM thắng AP một ít có thể vẫn để lại trade-off về chi phí, nếu thực đo được. Không lựa chọn seed/config bằng cách nhìn độ gần các khoảng HC.

## Đánh giá chiến lược

- Chiến lược gộp experiments rồi ánh xạ reviewer là phù hợp để tổ chức công việc. Khi viết reply, mỗi reviewer cần một câu trả lời độc lập; không dùng “giống reply của reviewer khác”.
- File kế hoạch nói chưa đọc technical supplement. Vì vậy, cần dẫn ngay Tables 8–16, C.3 và B.6 trước khi hứa thí nghiệm mới. Các bảng đó đã có controlled ablations, per-task errors, decoding outcomes và ba training seeds.
- D01: chứng minh metric tương đương trên canonical single-token labels; actual free-form outputs vẫn cần audit. PFD T5 51.88 chưa được xác định chắc chắn là trung bình hai order. E12 ghi 1/d là đúng theo Eqs. 4/8; nhận định 1/sqrt(d) trong AI review và trả lời trước của mình cần sửa.
- E03 cần phân biệt teacher admissibility A trong B.7 với hai sample gates c và kappa; giữ hoặc báo rõ normalization và effective KD strength. E02 cần oracle gap của từng bank để tránh gán toàn bộ training gain cho giảm misrouting cost.
- Ưu tiên D01, E01, E02, E05 và E07; E03 chỉ làm khi đủ thời gian. E08/E09/E10 mới là các chiến dịch tốn compute; không cần hứa tất cả để có một rebuttal tốt.

## Cách dùng

- Các file .txt gốc vẫn là template reply dưới 1.500 ký tự. File Markdown này đã mở rộng thành tài liệu lập kế hoạch, nên không còn bảo đảm giới hạn ký tự; phần HC phải được thay bằng dữ liệu thực trước khi dùng trong reply.
- Các ô trước đây để trống nay có số đã báo [P], phép tính [D], khoảng giả định [HC] hoặc mục chưa xác định [?]. Chỉ thay template .txt bằng số đo thật khi chuẩn bị reply và đếm lại 1.500 ký tự. Khoảng HC không phải kết quả để nộp.
- Một reply cho mỗi official reviewer là cách soạn bảo thủ theo giới hạn bạn cung cấp; không giả định được gửi nhiều reply để vượt giới hạn. AI reply là tùy chọn. Các bảng S1–S4 để làm việc và không được dán toàn bộ vào reply 1.500 ký tự.
- References Table/Section trong replies trỏ tới technical supplement, trừ khi ghi PFD hoặc Eq. trong main paper. Các số đã có được giữ nguyên và gắn [P]; các điểm cần đối chiếu provenance được đánh dấu AUDIT.

## Reviewer XnXF

**Template gốc trong file .txt: 1243 ký tự, còn 257. Số đếm này KHÔNG áp dụng cho bảng HC mở rộng dưới đây.**

Điền audit metric, EPI, oracle gap, gate controls và timing. AP ở dòng gate chỉ dùng nếu đã train full sequence; nếu chỉ train vài stage, đổi AP thành local score và ghi stage. Các references bên dưới là supplement, trừ PFD Table 14.

### Bản làm việc có kịch bản HC chưa phải reply để nộp

For canonical one-token labels, LCS=I[p=y], so ROUGE-L F1=2LCS/(1+1)=accuracy. This holds for all 44 label pairs across the three classification tasks; free-form outputs require the audit below. Our 45 dataset files and core ROUGE scorer match the PFD release. PFD 51.88 is published (Table 14); the 0.62 margin remains descriptive.

Supp. Table 8 fixes the expert bank; Table 14 crosses routing and training. The single-component control is not EPI. The EPI-style control uses multiple class means and shared covariance.

Table 15 fixes routing: O4 AP is 80.23/80.78/81.47 for Base/Geometry/Full. Oracle-gap and KD controls separate general transfer from lower misrouting cost; Proposition 2 alone does not establish this.

Rank-0 teacher selection and rank-8 inference serve different roles. Teacher disagreement is measured on current training inputs. A.3 caches factors; practical efficiency still requires timing.

| Check | Giá trị đã có hoặc kịch bản HC chưa đo |
| --- | --- |
| EM vs ROUGE-L mismatches | [HC] 0/300 ở final test của 3 classification tasks; audit toàn stage riêng |
| PFD-rule O1 AP/FT | [HC] 52.50 / 0.00 nếu actual-output metric audit bằng nhau ở mọi stage |
| EPI-style O4 AP/FT | [HC] AP 81.10–81.40; FT 0.08–0.30; độ tin cậy thấp |
| Base/Full oracle gaps | [HC] Base 0.13–0.18 pp; [P] Full khoảng 0.09 pp |
| Correct loss; misroute regret Base/Full | [D] Correct loss khoảng 0.196–0.198 / 0.184–0.186; [HC/D] pooled regret 0.66–0.91 / khoảng 0.45 |
| Full/ungated/output-only/alternative AP | [P] Full 81.47; [HC] 80.85–81.30 / 80.95–81.40 / 80.80–81.25 nếu train đủ full sequence; không áp cho local stages |
| Eligible teacher disagreement | [HC] 1–5%; đây là giả thuyết, không suy từ 429 test route changes |
| Inference; training overhead | [HC] T100/T15 = 1.03–1.11 khi signature scoring chiếm 0.5–2% E2E tại T15; [HC] Full step = 1.10–1.40 × CE step |

### Khi chưa có dữ liệu

Nếu chưa có gate controls, bỏ dòng đó và giữ giới hạn mechanistic claim. Nếu chưa có actual-output audit, không đổi câu điều kiện thành khẳng định hai evaluator bằng nhau trên toàn test.

## Reviewer 412808

**Template gốc trong file .txt: 1074 ký tự, còn 426. Số đếm này KHÔNG áp dụng cho bảng HC mở rộng dưới đây.**

Điền model/prompt và cấu hình đo ở bảng S3. E2E gồm query representation, routing, switching và generation. Giữ cùng expert bank và visible input. Nếu chỉ có description similarity thì không gọi đó là prompt LLM baseline.

### Bản làm việc có kịch bản HC chưa phải reply để nộp

Task descriptions offer a valid alternative for task-ID-free expert selection. The comparison below uses the same expert bank and query information.

Frozen features impose a real limit: fitting cannot recover information absent from h(x). Similar marginals need not imply identical joint distributions, motivating the dependence correction. Supp. Table 8 changes only routing and reduces errors from 1,079 to 189/70,861; this supports the tested regime, not recovery from feature collapse.

The contribution couples immutable distributional signatures with current-data regularization of the new expert in competing regions. Table 14 isolates both effects; standard KL itself is not claimed as novel.

A.3 caches determinants and low-rank factors; dense determinants are not recomputed per query. C.1 includes linear expert growth. Timing at 50/100 signatures measures computational scaling, not 100-task CL quality.

| Router | O4 AP | E2E tại T15 / T50 / T100 |
| --- | --- | --- |
| Prototype | [P] 80.70 | [HC] 0.98–1.00 B / 0.98–1.01 B / 0.98–1.02 B; giả định scoring rất nhỏ |
| Description similarity | [HC] 79.5–81.2; rất ít cơ sở | [?] Phụ thuộc encoder, caching và descriptions |
| Prompt LLM | [HC] 80.9–81.6; rất ít cơ sở, có thể hơn SigRoute | [?] Chưa có model/prompt/token budget |
| SigRoute | [P] 81.47 | [D từ HC] B / 1.012–1.047 B / 1.028–1.113 B |

### Khi chưa có dữ liệu

Nếu chưa chạy semantic baseline, bỏ bảng và thay câu thứ hai bằng: A semantic-router comparison remains missing; we do not claim superiority over it. Không biến giới hạn representation thành tuyên bố mọi semantic router đều thất bại.

## Reviewer dKAb

**Template gốc trong file .txt: 1150 ký tự, còn 350. Số đếm này KHÔNG áp dụng cho bảng HC mở rộng dưới đây.**

**AUDIT trước khi tái sử dụng đoạn tiếng Anh:** FT=0.43/0.27 bên dưới được chép từ Table 15, nhưng chưa khớp với upper bound suy từ Table 9 và giả thiết fixed router. Cần đối chiếu log trước khi dùng cặp số này làm lập luận rebuttal.

Giữ reviewer này bằng claim vừa đủ và nguồn appendix cụ thể. Regret = loss(selected expert) - loss(task-ID expert), trên cùng misrouted examples. Không dùng số route errors để thay conditional regret.

### Bản làm việc có kịch bản HC chưa phải reply để nộp

We agree that the contribution is regime-dependent. Supp. Table 16 separates SuperNI O1 isolation (51.86 AP) from the full method (52.50); with the full router, Base/Geometry/Full score 52.07/52.35/52.50. We do not claim a statistically established gain from 0.64 alone.

Under greater overlap, Table 15 fixes the router on Long O4: AP 80.23/80.78/81.47 and FT 0.43/0.27/0.05. Table 9 exposes failures too: MultiRC errors rise from 4 to 65 with the correction. Distribution fitting cannot recover task information lost by the frozen features.

The objective is asymmetric: only the new expert changes. C.3 reports routing errors old-to-new 264->146 and new-to-old 126->43 after router correction; these are not evidence that training repairs both directions. The table separates training effects using identical routes.

| Conditional regret có dấu | Base | Full |
| --- | --- | --- |
| Old-to-new | [HC] 0.65–0.95 | [HC] 0.45–0.60 |
| New-to-old | [HC] 0.30–0.65 | [HC] 0.15–0.45 |

C.1 reports about 0.225 MB/signature and 9.4 MB/rank-8 T5 adapter (FP32). Costs grow with task count; 50/100-signature timing does not establish longer-sequence accuracy.

| Tasks | 50 | 100 |
| --- | --- | --- |
| E2E relative to T15 | [D từ HC] 1.012–1.047 B | [D từ HC] 1.028–1.113 B |
| Ví dụ toán học nếu B=200 ms | [D từ HC] 202–209 ms | [D từ HC] 206–223 ms |

### Khi chưa có dữ liệu

Nếu chưa có directional loss, bỏ bảng regret, giữ lời giải thích bất đối xứng và chỉ dẫn C.3. Nếu chưa đo latency, bỏ bảng timing; không nói đã có bằng chứng 100-task quality.

## Reviewer 9Fvu

**Template gốc trong file .txt: 1183 ký tự, còn 317. Số đếm này KHÔNG áp dụng cho bảng HC mở rộng dưới đây.**

Bảng ngân sách đầy đủ ở S3. Paired CI phải ghi loại: across training seeds hoặc bootstrap test examples conditional on checkpoints. Chỉ điền chữ matched nếu thực sự kiểm soát budgets và protocol.

### Bản làm việc có kịch bản HC chưa phải reply để nộp

Supp. Table 8 fixes experts and predictions: changing only routing raises O4 AP 80.70->81.47. Table 14 crosses router and training choices, separating these effects from adding experts.

B.6 already reports three T5 training seeds (mean+/-SD): SuperNI O1 52.01+/-0.40 and Long O4 81.42+/-0.12. Main tables show seed 42. These are not paired cross-method significance tests; the CI below states the uncertainty for a specific contrast.

Table 9 provides per-task errors, including the MultiRC regression 4->65. C.3 reports 163 improved and 54 worsened decoded answers after correction. Overlap-conditioned regret, calibration and concrete output cases extend this analysis.

C.1 counts signature and adapter storage. Internal fixed-bank controls do not establish resource fairness against TreeLoRA/GainLoRA/InfLoRA; each comparison needs matched settings and measured budgets.

| Additional evidence | Giá trị đã có hoặc kịch bản HC chưa đo |
| --- | --- |
| Full-Base paired AP delta | [P] seed42: +1.24 pp; [HC] mean paired gain +1.0–1.5 pp |
| Paired 95% CI | [D] n=3: mean_delta ± 2.484 × SD_delta; không có CI thực nghiệm trước khi có paired seeds |
| SigRoute budget and matched baseline | [P/D] AP 81.47; expert params khoảng 2.36 M đang train / 35.4 M lưu 15 experts; [?] matched-baseline performance chưa suy ra |
| High-overlap conditional regret Base/Full | [HC] Full = 0.50–0.75 × Base nếu Base regret dương; không phải guarantee |
| Global calibration | [HC] ECE 0.001–0.003; multiclass Brier 0.002–0.006; cần uncertainty-subset analysis |
| E2E T15/T50/T100 | [D từ HC] B / 1.012–1.047 B / 1.028–1.113 B |

Larger-bank timing alone is not longer-sequence quality evidence.

### Khi chưa có dữ liệu

Nếu chưa reproduce external baseline, bỏ dòng matched baseline và nói rõ resource-matched comparison chưa có. Không dùng bảng resource estimates để kết luận đã matched compute.

## Reviewer AI_optional

**Template gốc trong file .txt: 1203 ký tự, còn 297. Số đếm này KHÔNG áp dụng cho bảng HC mở rộng dưới đây.**

Không ưu tiên hơn bốn official reviewers. T5 51.88 thuộc PFD Table 14 bổ sung; chưa đủ căn cứ khẳng định chắc chắn averaged hoặc chắc chắn O1. Trình bày nguồn và giới hạn.

### Bản làm việc có kịch bản HC chưa phải reply để nộp

PFD 51.88 comes from its additional T5 experiment (Table 14); its general primary-results averaging statement does not unambiguously identify this value as a two-order average. We will clarify provenance and avoid an order-matched superiority claim.

Supp. C.6/Table 16 explicitly attribute most SuperNI gains to isolation. Tables 8/14 control the expert bank and separate routing/training. B.6 reports three T5 training seeds; this does not establish uncertainty for LLaMA margins.

For each bank, oracle AP - routed AP = (100/T) sum_u sum_{v!=u} p_uv*c_uv, with c_uv=E[L_v-L_u | task u, route v]. This directly tests Eq. 1 and distinguishes oracle improvement from reduced routing cost.

| Bank | Oracle AP | Routed AP | Gap pp |
| --- | --- | --- | --- |
| Base | [HC] 80.36–80.41 | [P] 80.23 | [HC] 0.13–0.18 |
| Geometry | [HC] 80.88–80.92 | [P] 80.78 | [HC] 0.10–0.14 |
| Full | [P] 81.56 | [P] 81.47 | [D] khoảng 0.09 |

A.4 defines the weights/smoothing; A.3 defines effective rank; B.7 specifies teacher admissibility and normalization. We will surface these definitions and the training asymmetry, clarify positioning against LEMoE/MixLoRA-DSI, and correct notation and figure labels. Eqs. 4/8 normalize scores by 1/d, not 1/sqrt(d). Larger-bank timing and longer-sequence accuracy are separate evaluations.

### Khi chưa có dữ liệu

Nếu chưa có decomposition, bỏ bảng và chỉ nhận cần phân tích trực tiếp hơn. Sửa các claim dự kiến sửa thành đã sửa chỉ sau khi bạn thực sự cập nhật tài liệu được phép.

## Bảng làm việc không thuộc giới hạn reply


### S1 Metric routing and error cost

**D01 Actual prediction audit**

Dùng đúng raw predictions của run paper và scorer PFD; không canonicalize thêm để ép equality. Tổng hợp cả stage matrix nếu báo FT.

| Classification task | N final test | EM | ROUGE L | Mismatches |
| --- | --- | --- | --- | --- |
| SST 2 | [D] 100, từ dataset audit trước | [?] a1 từ prediction thật | [HC] bằng a1 | [HC] 0 |
| Sentiment140 | [D] 100, từ dataset audit trước | [?] a2 từ prediction thật | [HC] bằng a2 | [HC] 0 |
| Emotion | [D] 100, từ dataset audit trước | [?] a3 từ prediction thật | [HC] bằng a3 | [HC] 0 |

**D01 Aggregate protocol**

Đơn vị AP/FT là percentage points. Source/order của PFD phải được ghi đúng mức độ xác định.

| Order | Original AP | PFD rule AP | PFD rule FT |
| --- | --- | --- | --- |
| O1 | [P] 52.50 | [HC] 52.50 nếu audit không khác | [HC] 0.00 nếu toàn stage không khác |
| O2 | [P] 51.85 | [HC] 51.85 nếu audit không khác | [HC] 0.00 nếu toàn stage không khác |

**E01 Fixed bank router control**

EPI range là kịch bản chủ quan, không suy được bằng nội suy từ Table 8. Không có ánh xạ duy nhất từ 250–650 routing errors sang AP 81.10–81.40: task weights và prediction consequences phải được kiểm tra. Cùng full bank, 81.56 là task-ID oracle score, không phải upper bound tuyệt đối vì cross-task expert có thể đúng trên một số mẫu mà own expert sai.

Long O4, cùng full expert bank, embeddings và split. EPI-style = class means + shared covariance; chỉ dùng prefix statistics khi tính FT. Các dòng đã có được chép từ Table 8; EPI là một kịch bản giả định, không phải reproduction result.

| Router | Errors / 70861 | AP | FT |
| --- | --- | --- | --- |
| Prototype | [P] 1079 | [P] 80.70 | [P] 0.693 |
| EPI style | [HC] 250–650 | [HC] 81.10–81.40 | [HC] 0.08–0.30 |
| K5 rank0 | [P] 390 | [P] 81.36 | [P] 0.104 |
| SigRoute rank8 | [P] 189 | [P] 81.47 | [P] 0.053 |

**E02 Fixed routes and per bank oracle**

**AUDIT:** khoảng dưới đây cho final AP; không dùng chúng để thay FT=0.43/0.27 đã báo. Xem FT bound ở đầu file. Oracle AP và gap là hai đại lượng liên kết: oracle = routed + gap.

Cùng routes và sample IDs; loss = 1 − EM. G = oracle AP − routed AP. Correct loss là absolute loss trên correctly routed subset; regret có dấu, không clip. Ghi N từng subset; task-macro weights khớp AP. Missing cache cần decode bù.

| Bank | Oracle AP | Routed AP | Gap pp | Correct loss | Old-to-new regret | New-to-old regret |
| --- | --- | --- | --- | --- | --- | --- |
| Base | [HC] 80.36–80.41 | [P] 80.23 | [HC] 0.13–0.18 | [D] 0.1961–0.1981 | [HC] 0.65–0.95 | [HC] 0.30–0.65 |
| Geometry | [HC] 80.88–80.92 | [P] 80.78 | [HC] 0.10–0.14 | [D] 0.1906–0.1926 | [HC] 0.55–0.75 | [HC] 0.20–0.55 |
| Full | [P] 81.56 | [P] 81.47 | [D] khoảng 0.09 | [D] 0.1837–0.1857 | [HC] 0.45–0.60 | [HC] 0.15–0.45 |


### S2 Gates teacher selection and uncertainty

**E03 Local training controls**

Các khoảng local-score là mức tăng giả định so với cùng no-DR branch, không suy ra được từ full-sequence +0.69 AP. Regret ratios chỉ dùng khi c0>0; nếu c0 gần 0 hoặc âm, báo chênh lệch tuyệt đối. Eligible task pairs 35/105 không có nghĩa 33.3% training samples bật DR.

Chọn stages bằng train/dev; cùng frozen history, initialization, data order và seeds. Báo A, c, kappa, normalization và effective KD strength. Local score không được gọi full-sequence AP. Alternative teacher phải được định nghĩa; random eligible teacher chưa phải noncompeting.

| Objective | Local score change vs no DR | Eligible fraction | Relative KD strength | Misroute regret relative to no DR |
| --- | --- | --- | --- | --- |
| Geometry no DR | [D] 0 pp theo định nghĩa baseline | [D] 0 cho DR | [D] 0 | [D] c0 |
| Full | [HC] +0.2 đến +1.0 pp | [?] f_A đo từ input; không suy từ 35/105 pairs | [D] 1.0 quy ước chuẩn hóa | [HC] 0.70–0.90 c0 |
| Ungated KD | [HC] −0.2 đến +0.5 pp | [D] 100% nếu bỏ cả A và gates | [HC design] 0.9–1.1 để match Full | [HC] 0.85–1.05 c0 |
| Output only | [HC] 0 đến +0.7 pp | [?] f_A nếu còn giữ A; phải ghi rõ | [HC design] 0.9–1.1 để match Full | [HC] 0.80–1.00 c0 |
| Alternative teacher | [HC] −0.3 đến +0.4 pp | [?] policy-dependent | [HC design] 0.9–1.1 để match Full | [HC] 0.90–1.10 c0 |

**E04 Teacher agreement**

Khoảng 1–8% / 1–5% / 0.5–3% là happy-case hypotheses có độ tin cậy thấp. Không suy chúng từ test route-change rate 429/70861. Nếu mass-weighted disagreement cao, cần rank0-vs-rank8 teacher ablation thay vì chỉ gọi đó là intentional design.

Đo trên current train/dev theo từng stage. Eligible set phải ghi theo rank0/rank8 hay intersection; không đổi quy tắc argmax-then-admissibility. Mass-weighted disagreement dùng cùng định nghĩa trọng số c×kappa đã khóa.

| Subset | N hoặc mẫu số | Different teacher |
| --- | --- | --- |
| All current inputs | [?] N_train/dev đúng manifest | [HC] 1–8% |
| Eligible inputs | [?] N_eligible, không phải 35 pairs | [HC] 1–5% |
| Gate mass weighted | [?] tổng trọng số c×kappa trên eligible inputs | [HC] 0.5–3% tổng gate mass |

**E05 Existing seed statistics**

Các giá trị [P] đã có trong B.6, không phải paired significance. SD giữa training seeds khác bootstrap uncertainty và partition seed variation.

| T5 setting | Training seeds | Mean AP đã báo | SD đã báo |
| --- | --- | --- | --- |
| SuperNI O1 | [P] 3 | [P] 52.01 | [P] 0.40 |
| SuperNI O2 | [P] 3 | [P] 51.85 | [P] 0.39 |
| Long O3 | [P] 3 | [P] 81.88 | [P] 0.50 |
| Long O4 | [P] 3 | [P] 81.42 | [P] 0.12 |

**E05 Paired contrast**

Ví dụ TOÁN HỌC, không phải CI đã đo: nếu n=3, mean_delta=1.24 và SD_delta=0.20, paired t CI là khoảng [0.74, 1.74]. Nếu mean_delta=0.69 và SD_delta=0.15 thì khoảng [0.32, 1.06]. Cần đúng paired SD; không lấy SD=0.12 của Full thay vào.

Ghi seed IDs, số seeds và CI estimator. Không dùng published baseline point estimate như paired samples. Bootstrap phải giữ pairing và phân tầng theo task.

| Contrast | Paired design | Delta AP HC | 95% CI | Estimator |
| --- | --- | --- | --- | --- |
| Full vs Base | [HC design] 3 training seeds; SD_delta 0.10–0.25 | [P] seed42 +1.24; [HC] mean +1.0–1.5 | [D] mean_delta ± 2.484 SD_delta | Paired t interval nếu giả thiết phù hợp; n nhỏ |
| Full vs Geometry | [HC design] 3 training seeds; SD_delta 0.08–0.18 | [P] seed42 +0.69; [HC] mean +0.4–0.9 | [D] mean_delta ± 2.484 SD_delta | Paired t interval; không dùng Full SD thay SD_delta |
| SigRoute vs EPI router | Cùng bank và examples | [HC] +0.07–0.37 | [?] Bootstrap từ predictions; chưa biết CI | Task-stratified paired bootstrap, conditional on bank |


### S3 Runtime semantic routing and resources

**E06 E07 Matched inference measurements**

Ghi GPU, batch, precision, input/output lengths, decode settings, adapter residency và semantic model/prompt. E2E gồm embedding/routing/switching/generation. T=50/100 synthetic signatures chỉ đo compute scaling.

| Router | O4 AP | E2E T15 | T50 | T100 |
| --- | --- | --- | --- | --- |
| Prototype | [P] 80.70 | [HC] 0.98–1.00 B | [HC] 0.98–1.01 B | [HC] 0.98–1.02 B |
| EPI style | [HC] 81.10–81.40 | [?] B_E | [?] đo thực | [?] đo thực |
| Description similarity | [HC] 79.5–81.2, rất yếu | [?] phụ thuộc encoder | [?] phụ thuộc số descriptions | [?] đo thực |
| Prompt LLM | [HC] 80.9–81.6, rất yếu | [?] phụ thuộc model/tokens | [?] đo thực | [?] đo thực |
| SigRoute | [P] 81.47 | [?] B ms đo tại T15 | [D từ HC] 1.012–1.047 B | [D từ HC] 1.028–1.113 B |

**E07 Detailed SigRoute cost**

Dùng cùng workload; warmup và device synchronization. KB/MB theo decimal. Training đo teacher-forward overhead trên cùng batches; signature fitting báo riêng.

| Measurement | Giá trị hoặc khoảng HC | Ý nghĩa |
| --- | --- | --- |
| Embedding / scoring / switching | [?] embedding; [HC] scoring T15 = 0.005–0.02 B; [HC] switching ≤0.01 B nếu adapters resident | B là E2E ms ở T15; không phải timing đã đo |
| E2E p50 / p95 | [?] B ms; [HC] p95/p50 khoảng 1.05–1.25 | Budget mong muốn, phụ thuộc batching/load |
| Throughput | [D] xấp xỉ 1000/B queries/s chỉ khi b=1, chạy tuần tự | Batching/concurrency phải benchmark riêng |
| Signature bank / all adapters at T15 | [D] 3.3801 / khoảng 141.6 MB, FP32 | Từ 225340 bytes/signature và 2.36 M params/expert |
| Signature bank / all adapters at T50 | [D] 11.267 / khoảng 472 MB, FP32 | Persistent arrays/weights, chưa gồm runtime overhead |
| Signature bank / all adapters at T100 | [D] 22.534 / khoảng 944 MB, FP32 | Không phải peak GPU memory |
| Peak GPU / CPU memory | [D] resident FP32 weights ở T15 khoảng 3.225 GB gồm backbone; [?] peak lớn hơn và chưa định lượng được | Không suy peak từ weights; còn activations/KV/optimizer |
| CE / Geometry / Full train step | [HC] 1.00 / 1.00–1.05 / 1.10–1.40 × t_CE | Cùng microbatch/length; old-teacher forwards có thể vượt range này |
| Signature fitting per task | [?] Không có thời gian đo trong paper | N, d, K, SVD implementation và CPU threads quyết định |

**D02 E10 External resource comparison**

Published AP/FT được điền để làm anchor, KHÔNG phải dự báo cho resource-matched rerun. Có quá ít cơ sở để đặt khoảng thắng riêng cho từng baseline. Mục tiêu +0.3–1.5 AP chỉ là một kết quả thuận lợi đáng báo nếu đo được; không phải threshold chọn baseline/config.

Ghi published/reproduced, settings, orders và sự tương thích task-ID-free. Tách trainable parameters khỏi cumulative stored parameters. Không gọi matched chỉ vì cùng LoRA rank; chưa match thì báo phạm vi so sánh.

| Method | Published O4 AP / FT | Matched-budget HC | Trainable / stored expert params | Peak / E2E |
| --- | --- | --- | --- | --- |
| SigRoute | [P] 81.47 / 0.05 | [HC goal] hơn comparator 0.3–1.5 AP ở budget thực sự matched; chưa có kết quả | [P/D] khoảng 2.36 M / 35.4 M cho 15 experts; chưa gồm backbone | [?] cần đo; không dùng stored MB làm peak |
| TreeLoRA | [?] không có T5 O4 entry trong main Table 1 | [?] không thể suy absolute AP từ paper | [?] architecture/config-dependent | [?] cần đo |
| GainLoRA InfLoRA variant | [P] 77.54 / 1.25, protocol gốc | [?] không chuyển published score sang matched-budget score | [?] cần đúng config/rank/branches | [?] cần đo |
| InfLoRA | [P] 75.79 / 3.47, protocol gốc | [?] không chuyển published score sang matched-budget score | [?] cần đúng config | [?] cần đo |


### S4 Overlap calibration failures and optional runs

**E08 E11 Overlap and calibration**

Bảng bin dưới đây là một phân bổ GIẢ LẬP minh họa: N cộng thành 70,861 và errors cộng thành 189, chứ không phải overlap histogram đã đo. Bins thật phải khóa bằng train/dev; test N không được ép bằng các con số này. Global ECE thấp không đủ mạnh: với 189/70861 errors, confidence=1 cho mọi prediction đã cho ECE khoảng 0.00267 và Brier khoảng 0.00533. Vì vậy cần uncertainty-subset reliability và comparison với constant-confidence baseline.

Định nghĩa overlap bins bằng train/dev trước test. Nếu dùng temperature calibration, fit dev và cố định test. Ghi N mỗi bin và weighting; tương quan overlap–gain không tự chứng minh causal mechanism.

| Overlap bin | N kịch bản minh họa | Routing errors và rate | Regret Full / Base nếu Base >0 | ECE / Brier HC |
| --- | --- | --- | --- | --- |
| Low | [HC toy] 49603 | [HC toy] 5; khoảng 0.010% | [HC] 0.80–1.10; ít lỗi nên rất nhiễu | [HC] ECE 0.0001–0.003; Brier 0–0.0005 |
| Medium | [HC toy] 14172 | [HC toy] 35; khoảng 0.247% | [HC] 0.60–0.90 | [HC] ECE 0.001–0.01; Brier 0.002–0.008 |
| High | [HC toy] 7086 | [HC toy] 149; khoảng 2.103% | [HC] 0.50–0.75 | [HC] ECE 0.005–0.03; Brier 0.015–0.06 |

**E11 Concrete cases**

Lấy cả improved và regressed cases theo quy tắc chọn công bố trước. Mỗi case lưu query/target, true/routed task, own/receiver output và before/after loss. Table 9 có MultiRC 4→65 và IMDb 18→27 để bắt đầu phân tích.

| Case | Số aggregate có thật | Task ứng viên để tìm trong cache | Query / target / outputs |
| --- | --- | --- | --- |
| Improved | [P] 163 decoded improvements; 309 route corrections, hai nhóm không đồng nhất | Yelp/Amazon/MNLI có nhiều route corrections (Table 9) | [?] lấy sample thật; không tạo câu ví dụ rồi coi là empirical case |
| Regressed | [P] 54 decoded regressions; 108 route regressions | MultiRC: [P] 4→65 errors; IMDb: [P] 18→27 | [?] cần true/routed task và cả outputs của đúng sample |
| Unchanged decoded outcome | [P] 212 trong 429 route changes không đổi decoding correctness | [?] task cụ thể chưa biết từ aggregate | [?] kiểm tra case receiver vẫn đúng hoặc cả hai đều sai |

**E08 E09 E12 Optional new evaluations**

Chỉ điền khi thực sự chạy; không cần hứa trong reply. E09 phải là các task thật. E12 thay gate temperature quanh score đã normalize 1/d; cùng train/dev tuning budget. T=50/100 signature timing không điền vào bảng quality này.

| Evaluation | Điều kiện HC | AP hoặc oracle gap / FT | Routing error |
| --- | --- | --- | --- |
| Overlap stress pair | Còn thông tin phân biệt task trong h(x) | [HC goal] giảm conditional regret 10–30% so control; absolute AP chưa suy ra | [HC goal] giảm error tương đối 10–30%, không phải pp |
| Identical inputs and hidden conflicting tasks | Balanced 2 tasks, identical observable input distributions | [D] không kỳ vọng routing giải quyết bất khả định; prediction AP còn tùy output maps | [D] Bayes routing error ≥50% |
| 25 real tasks | Tasks mới có độ khó/separability tương tự; chưa có dữ liệu | [HC] AP = oracle_AP − (0.1–0.5 pp); FT 0–0.3 pp | [HC] macro error 0.3–1.0%; phải kiểm tra jointly |
| 50 real tasks | Tasks mới có độ khó/separability tương tự; chưa có dữ liệu | [HC] AP = oracle_AP − (0.2–1.0 pp); FT 0–0.6 pp | [HC] macro error 0.5–2.0%; không suy từ synthetic bank |
| Gate temperature 0.5 / 1 / 2 | Nếu retrain full O4 bank, giữ router rank8 | [HC] AP 81.2–81.6; FT 0.03–0.15; không chọn temperature bằng test | [D] 189/70861 nếu router/signatures thật sự giữ nguyên |


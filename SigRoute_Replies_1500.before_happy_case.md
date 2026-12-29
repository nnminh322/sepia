# SigRoute reviewer replies within 1500 characters

## Đánh giá chiến lược

- Chiến lược gộp experiments rồi ánh xạ reviewer là phù hợp để tổ chức công việc. Khi viết reply, mỗi reviewer cần một câu trả lời độc lập; không dùng “giống reply của reviewer khác”.
- File kế hoạch nói chưa đọc technical supplement. Vì vậy, cần dẫn ngay Tables 8–16, C.3 và B.6 trước khi hứa thí nghiệm mới. Các bảng đó đã có controlled ablations, per-task errors, decoding outcomes và ba training seeds.
- D01: chứng minh metric tương đương trên canonical single-token labels; actual free-form outputs vẫn cần audit. PFD T5 51.88 chưa được xác định chắc chắn là trung bình hai order. E12 ghi 1/d là đúng theo Eqs. 4/8; nhận định 1/sqrt(d) trong AI review và trả lời trước của mình cần sửa.
- E03 cần phân biệt teacher admissibility A trong B.7 với hai sample gates c và kappa; giữ hoặc báo rõ normalization và effective KD strength. E02 cần oracle gap của từng bank để tránh gán toàn bộ training gain cho giảm misrouting cost.
- Ưu tiên D01, E01, E02, E05 và E07; E03 chỉ làm khi đủ thời gian. E08/E09/E10 mới là các chiến dịch tốn compute; không cần hứa tất cả để có một rebuttal tốt.

## Cách dùng

- Mỗi bản dưới đây là một reply độc lập, kể cả bảng, dưới 1.500 ký tự khi chưa điền. Bản .txt dùng ASCII nên số ký tự Unicode và UTF-16 bằng nhau. Số đếm bao gồm spaces, xuống dòng và Markdown table syntax, không bao gồm tiêu đề/note tiếng Việt.
- Ô số liệu mới để trống. Điền bằng kết quả thật, thêm setup tối thiểu bằng khoảng ký tự còn lại, rồi đếm lại. Không nộp bản còn ô trống hoặc dùng câu kết luận thắng trước khi nhìn kết quả. Nếu không có một thí nghiệm, xóa dòng tương ứng và dùng giới hạn đã nêu.
- Một reply cho mỗi official reviewer là cách soạn bảo thủ theo giới hạn bạn cung cấp; không giả định được gửi nhiều reply để vượt giới hạn. AI reply là tùy chọn. Các bảng S1–S4 để làm việc và không được dán toàn bộ vào reply 1.500 ký tự.
- References Table/Section trong replies trỏ tới technical supplement, trừ khi ghi PFD hoặc Eq. trong main paper. Các số đã có được giữ nguyên; ô trống không có nghĩa là 0.

## Reviewer XnXF

**1243 ký tự; còn 257 trước giới hạn 1500.**

Điền audit metric, EPI, oracle gap, gate controls và timing. AP ở dòng gate chỉ dùng nếu đã train full sequence; nếu chỉ train vài stage, đổi AP thành local score và ghi stage. Các references bên dưới là supplement, trừ PFD Table 14.

### Nội dung để dán

For canonical one-token labels, LCS=I[p=y], so ROUGE-L F1=2LCS/(1+1)=accuracy. This holds for all 44 label pairs across the three classification tasks; free-form outputs require the audit below. Our 45 dataset files and core ROUGE scorer match the PFD release. PFD 51.88 is published (Table 14); the 0.62 margin remains descriptive.

Supp. Table 8 fixes the expert bank; Table 14 crosses routing and training. The single-component control is not EPI. The EPI-style control uses multiple class means and shared covariance.

Table 15 fixes routing: O4 AP is 80.23/80.78/81.47 for Base/Geometry/Full. Oracle-gap and KD controls separate general transfer from lower misrouting cost; Proposition 2 alone does not establish this.

Rank-0 teacher selection and rank-8 inference serve different roles. Teacher disagreement is measured on current training inputs. A.3 caches factors; practical efficiency still requires timing.

| Check | Result |
| --- | --- |
| EM vs ROUGE-L mismatches (n/N) |  |
| PFD-rule O1 AP/FT |  |
| EPI-style O4 AP/FT |  |
| Base/Full oracle gaps |  |
| Correct/misrouted loss (Base/Full) |  |
| Full/ungated/output-only/alternative AP |  |
| Eligible teacher disagreement (%) |  |
| Inference ms; training overhead (%) |  |

### Khi chưa có dữ liệu

Nếu chưa có gate controls, bỏ dòng đó và giữ giới hạn mechanistic claim. Nếu chưa có actual-output audit, không đổi câu điều kiện thành khẳng định hai evaluator bằng nhau trên toàn test.

## Reviewer 412808

**1074 ký tự; còn 426 trước giới hạn 1500.**

Điền model/prompt và cấu hình đo ở bảng S3. E2E gồm query representation, routing, switching và generation. Giữ cùng expert bank và visible input. Nếu chỉ có description similarity thì không gọi đó là prompt LLM baseline.

### Nội dung để dán

Task descriptions offer a valid alternative for task-ID-free expert selection. The comparison below uses the same expert bank and query information.

Frozen features impose a real limit: fitting cannot recover information absent from h(x). Similar marginals need not imply identical joint distributions, motivating the dependence correction. Supp. Table 8 changes only routing and reduces errors from 1,079 to 189/70,861; this supports the tested regime, not recovery from feature collapse.

The contribution couples immutable distributional signatures with current-data regularization of the new expert in competing regions. Table 14 isolates both effects; standard KL itself is not claimed as novel.

A.3 caches determinants and low-rank factors; dense determinants are not recomputed per query. C.1 includes linear expert growth. Timing at 50/100 signatures measures computational scaling, not 100-task CL quality.

| Router | O4 AP | E2E ms at T=15/50/100 |
| --- | --- | --- |
| Prototype |  |  |
| Description similarity |  |  |
| Prompt LLM |  |  |
| SigRoute |  |  |

### Khi chưa có dữ liệu

Nếu chưa chạy semantic baseline, bỏ bảng và thay câu thứ hai bằng: A semantic-router comparison remains missing; we do not claim superiority over it. Không biến giới hạn representation thành tuyên bố mọi semantic router đều thất bại.

## Reviewer dKAb

**1150 ký tự; còn 350 trước giới hạn 1500.**

Giữ reviewer này bằng claim vừa đủ và nguồn appendix cụ thể. Regret = loss(selected expert) - loss(task-ID expert), trên cùng misrouted examples. Không dùng số route errors để thay conditional regret.

### Nội dung để dán

We agree that the contribution is regime-dependent. Supp. Table 16 separates SuperNI O1 isolation (51.86 AP) from the full method (52.50); with the full router, Base/Geometry/Full score 52.07/52.35/52.50. We do not claim a statistically established gain from 0.64 alone.

Under greater overlap, Table 15 fixes the router on Long O4: AP 80.23/80.78/81.47 and FT 0.43/0.27/0.05. Table 9 exposes failures too: MultiRC errors rise from 4 to 65 with the correction. Distribution fitting cannot recover task information lost by the frozen features.

The objective is asymmetric: only the new expert changes. C.3 reports routing errors old-to-new 264->146 and new-to-old 126->43 after router correction; these are not evidence that training repairs both directions. The table separates training effects using identical routes.

| Fixed-route regret | Base | Full |
| --- | --- | --- |
| Old-to-new |  |  |
| New-to-old |  |  |

C.1 reports about 0.225 MB/signature and 9.4 MB/rank-8 T5 adapter (FP32). Costs grow with task count; 50/100-signature timing does not establish longer-sequence accuracy.

| Tasks | 50 | 100 |
| --- | --- | --- |
| E2E ms |  |  |

### Khi chưa có dữ liệu

Nếu chưa có directional loss, bỏ bảng regret, giữ lời giải thích bất đối xứng và chỉ dẫn C.3. Nếu chưa đo latency, bỏ bảng timing; không nói đã có bằng chứng 100-task quality.

## Reviewer 9Fvu

**1183 ký tự; còn 317 trước giới hạn 1500.**

Bảng ngân sách đầy đủ ở S3. Paired CI phải ghi loại: across training seeds hoặc bootstrap test examples conditional on checkpoints. Chỉ điền chữ matched nếu thực sự kiểm soát budgets và protocol.

### Nội dung để dán

Supp. Table 8 fixes experts and predictions: changing only routing raises O4 AP 80.70->81.47. Table 14 crosses router and training choices, separating these effects from adding experts.

B.6 already reports three T5 training seeds (mean+/-SD): SuperNI O1 52.01+/-0.40 and Long O4 81.42+/-0.12. Main tables show seed 42. These are not paired cross-method significance tests; the CI below states the uncertainty for a specific contrast.

Table 9 provides per-task errors, including the MultiRC regression 4->65. C.3 reports 163 improved and 54 worsened decoded answers after correction. Overlap-conditioned regret, calibration and concrete output cases extend this analysis.

C.1 counts signature and adapter storage. Internal fixed-bank controls do not establish resource fairness against TreeLoRA/GainLoRA/InfLoRA; each comparison needs matched settings and measured budgets.

| Additional evidence | Result |
| --- | --- |
| Full-Base AP delta; paired 95% CI |  |
| SigRoute/baseline: AP/FT; total params; VRAM |  |
| High-overlap regret Base/Full |  |
| ECE/Brier (dev-calibrated) |  |
| E2E ms at T=15/50/100 |  |

Larger-bank timing alone is not longer-sequence quality evidence.

### Khi chưa có dữ liệu

Nếu chưa reproduce external baseline, bỏ dòng matched baseline và nói rõ resource-matched comparison chưa có. Không dùng bảng resource estimates để kết luận đã matched compute.

## Reviewer AI_optional

**1203 ký tự; còn 297 trước giới hạn 1500.**

Không ưu tiên hơn bốn official reviewers. T5 51.88 thuộc PFD Table 14 bổ sung; chưa đủ căn cứ khẳng định chắc chắn averaged hoặc chắc chắn O1. Trình bày nguồn và giới hạn.

### Nội dung để dán

PFD 51.88 comes from its additional T5 experiment (Table 14); its general primary-results averaging statement does not unambiguously identify this value as a two-order average. We will clarify provenance and avoid an order-matched superiority claim.

Supp. C.6/Table 16 explicitly attribute most SuperNI gains to isolation. Tables 8/14 control the expert bank and separate routing/training. B.6 reports three T5 training seeds; this does not establish uncertainty for LLaMA margins.

For each bank, oracle AP - routed AP = (100/T) sum_u sum_{v!=u} p_uv*c_uv, with c_uv=E[L_v-L_u | task u, route v]. This directly tests Eq. 1 and distinguishes oracle improvement from reduced routing cost.

| Bank | Oracle AP | Routed AP | Gap |
| --- | --- | --- | --- |
| Base |  |  |  |
| Geometry |  |  |  |
| Full |  |  |  |

A.4 defines the weights/smoothing; A.3 defines effective rank; B.7 specifies teacher admissibility and normalization. We will surface these definitions and the training asymmetry, clarify positioning against LEMoE/MixLoRA-DSI, and correct notation and figure labels. Eqs. 4/8 normalize scores by 1/d, not 1/sqrt(d). Larger-bank timing and longer-sequence accuracy are separate evaluations.

### Khi chưa có dữ liệu

Nếu chưa có decomposition, bỏ bảng và chỉ nhận cần phân tích trực tiếp hơn. Sửa các claim dự kiến sửa thành đã sửa chỉ sau khi bạn thực sự cập nhật tài liệu được phép.

## Bảng làm việc không thuộc giới hạn reply


### S1 Metric routing and error cost

**D01 Actual prediction audit**

Dùng đúng raw predictions của run paper và scorer PFD; không canonicalize thêm để ép equality. Tổng hợp cả stage matrix nếu báo FT.

| Classification task | N | EM | ROUGE L | Mismatches |
| --- | --- | --- | --- | --- |
| SST 2 |  |  |  |  |
| Sentiment140 |  |  |  |  |
| Emotion |  |  |  |  |

**D01 Aggregate protocol**

Đơn vị AP/FT là percentage points. Source/order của PFD phải được ghi đúng mức độ xác định.

| Order | Original AP | PFD rule AP | PFD rule FT |
| --- | --- | --- | --- |
| O1 |  |  |  |
| O2 |  |  |  |

**E01 Fixed bank router control**

Long O4, cùng full expert bank, embeddings và split. EPI-style = class means + shared covariance; chỉ dùng prefix statistics khi tính FT. Các dòng đều để trống để xác nhận đúng run.

| Router | Errors / N | AP | FT |
| --- | --- | --- | --- |
| Prototype |  |  |  |
| EPI style |  |  |  |
| K5 rank0 |  |  |  |
| SigRoute rank8 |  |  |  |

**E02 Fixed routes and per bank oracle**

Cùng routes và sample IDs; loss = 1 − EM. G = oracle AP − routed AP. Correct loss là absolute loss trên correctly routed subset; regret có dấu, không clip. Ghi N từng subset; task-macro weights khớp AP. Missing cache cần decode bù.

| Bank | Oracle AP | Routed AP | Gap | Correct loss | Old to new regret | New to old regret |
| --- | --- | --- | --- | --- | --- | --- |
| Base |  |  |  |  |  |  |
| Geometry |  |  |  |  |  |  |
| Full |  |  |  |  |  |  |


### S2 Gates teacher selection and uncertainty

**E03 Local training controls**

Chọn stages bằng train/dev; cùng frozen history, initialization, data order và seeds. Báo A, c, kappa, normalization và effective KD strength. Local score không được gọi full-sequence AP. Alternative teacher phải được định nghĩa; random eligible teacher chưa phải noncompeting.

| Objective | Local score | Active % | KL scale | Misroute regret |
| --- | --- | --- | --- | --- |
| Geometry no DR |  |  |  |  |
| Full |  |  |  |  |
| Ungated KD |  |  |  |  |
| Output only |  |  |  |  |
| Alternative teacher |  |  |  |  |

**E04 Teacher agreement**

Đo trên current train/dev theo từng stage. Eligible set phải ghi theo rank0/rank8 hay intersection; không đổi quy tắc argmax-then-admissibility. Mass-weighted disagreement dùng cùng định nghĩa trọng số c×kappa đã khóa.

| Subset | N | Different teacher % |
| --- | --- | --- |
| All current inputs |  |  |
| Eligible inputs |  |  |
| Gate mass weighted |  |  |

**E05 Existing seed statistics**

Số đã có trong B.6, không phải paired significance. SD giữa training seeds khác bootstrap uncertainty và partition seed variation.

| T5 setting | Seeds | Mean AP | SD |
| --- | --- | --- | --- |
| SuperNI O1 | 3 | 52.01 | 0.40 |
| SuperNI O2 | 3 | 51.85 | 0.39 |
| Long O3 | 3 | 81.88 | 0.50 |
| Long O4 | 3 | 81.42 | 0.12 |

**E05 Paired contrast**

Ghi seed IDs, số seeds và CI estimator. Không dùng published baseline point estimate như paired samples. Bootstrap phải giữ pairing và phân tầng theo task.

| Contrast | Seeds | Delta AP | 95% CI | Estimator |
| --- | --- | --- | --- | --- |
| Full vs Base |  |  |  |  |
| Full vs Geometry |  |  |  |  |
| SigRoute vs EPI router |  |  |  |  |


### S3 Runtime semantic routing and resources

**E06 E07 Matched inference measurements**

Ghi GPU, batch, precision, input/output lengths, decode settings, adapter residency và semantic model/prompt. E2E gồm embedding/routing/switching/generation. T=50/100 synthetic signatures chỉ đo compute scaling.

| Router | O4 AP | E2E ms T15 | T50 | T100 |
| --- | --- | --- | --- | --- |
| Prototype |  |  |  |  |
| EPI style |  |  |  |  |
| Description similarity |  |  |  |  |
| Prompt LLM |  |  |  |  |
| SigRoute |  |  |  |  |

**E07 Detailed SigRoute cost**

Dùng cùng workload; warmup và device synchronization. KB/MB theo decimal. Training đo teacher-forward overhead trên cùng batches; signature fitting báo riêng.

| Measurement | Value | Unit |
| --- | --- | --- |
| Embedding / scoring / switching |  | ms |
| E2E p50 / p95 |  | ms |
| Throughput |  | queries per s |
| Signature bank / all adapters |  | MB |
| Peak GPU / CPU memory |  | GB |
| CE / Geometry / Full train step |  | ms |
| Signature fitting per task |  | s |

**D02 E10 External resource comparison**

Ghi published/reproduced, settings, orders và sự tương thích task-ID-free. Tách trainable parameters khỏi cumulative stored parameters. Không gọi matched chỉ vì cùng LoRA rank; chưa match thì báo phạm vi so sánh.

| Method | AP / FT | Trainable / total M | Peak GB | E2E ms |
| --- | --- | --- | --- | --- |
| SigRoute |  |  |  |  |
| TreeLoRA |  |  |  |  |
| GainLoRA |  |  |  |  |
| InfLoRA |  |  |  |  |


### S4 Overlap calibration failures and optional runs

**E08 E11 Overlap and calibration**

Định nghĩa overlap bins bằng train/dev trước test. Nếu dùng temperature calibration, fit dev và cố định test. Ghi N mỗi bin và weighting; tương quan overlap–gain không tự chứng minh causal mechanism.

| Overlap bin | N | Route error % | Regret Base / Full | ECE / Brier |
| --- | --- | --- | --- | --- |
| Low |  |  |  |  |
| Medium |  |  |  |  |
| High |  |  |  |  |

**E11 Concrete cases**

Lấy cả improved và regressed cases theo quy tắc chọn công bố trước. Mỗi case lưu query/target, true/routed task, own/receiver output và before/after loss. Table 9 có MultiRC 4→65 và IMDb 18→27 để bắt đầu phân tích.

| Case | True / routed task | Query and target | Before / after output |
| --- | --- | --- | --- |
| Improved |  |  |  |
| Regressed |  |  |  |
| Unresolved |  |  |  |

**E08 E09 E12 Optional new evaluations**

Chỉ điền khi thực sự chạy; không cần hứa trong reply. E09 phải là các task thật. E12 thay gate temperature quanh score đã normalize 1/d; cùng train/dev tuning budget. T=50/100 signature timing không điền vào bảng quality này.

| Evaluation | Setting | AP / FT | Route error % |
| --- | --- | --- | --- |
| Overlap stress pair |  |  |  |
| 25 real tasks |  |  |  |
| 50 real tasks |  |  |  |
| Gate temperature sweep |  |  |  |


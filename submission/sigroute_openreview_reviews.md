# SigRoute: Distributional Task Signatures for Expert Routing in Continual Learning of Large Language Models

> Extracted from OpenReview HTML (`SigRoute_ Distributional Task Signatures for Expert Routing in Continual Learning of Large Language Models _ OpenReview.html`).

---

## 1. General / Decision / AC / Meta Review

### Paper Decision

*Decision by Program Chairs 01 Dec 2026, 15:14 (modified: 01 Dec 2026, 16:36) Program Chairs, Area Chairs, Authors, Program Committee Submitted, Secondary Senior Program Committee, Senior Program Committee Revisions*

**Decision:** Reject

**Comment:**

This paper was not accepted to the AAAI-27 conference. The paper was reviewed by at least three human reviewers across Phase 1 and Phase 2, and was assessed by at least one senior member of the program committee. **This decision is final**. The provided reviews contain more detail, which we hope will be beneficial to the progress of this research.

---

### AC Phase2 Recommendation by Area Chairs

*AC Phase2 Recommendation by Area Chairs 14 Nov 2026, 19:54 (modified: 01 Dec 2026, 16:58) Program Chairs, Area Chairs, Senior Program Committee, Authors, Program Committee Submitted Revisions*

**Agrees with the SPC:** Yes, I agree with the SPC.

---

### Phase2 Meta Review of Submission17901 by Senior Program Committee uXFo

*Phase2 Meta Review by Senior Program Committee uXFo 10 Nov 2026, 21:58 (modified: 01 Dec 2026, 16:16) Program Chairs, Area Chairs, Senior Program Committee, Authors, Program Committee Submitted Revisions*

**Metareview:**

This paper was reviewed by four experts, with scores of **4, 2, 6, and 4**, indicating an overall assessment below the acceptance threshold. The reviewers acknowledge that SigRoute addresses a meaningful task-ID-free continual learning problem and presents a coherent routing-and-training design, but substantial concerns remain regarding novelty, scalability, evaluation rigor, and practical relevance.

**Pros**

1. The paper clearly motivates the need for routing among isolated LoRA experts when task identities are unavailable at inference time.
2. The distributional signature and competition-aware training form a coherent framework, and the controlled ablations provide useful evidence that routing quality matters especially when task distributions overlap.
3. The evaluation spans multiple benchmarks, task orders, and T5/LLaMA backbones, with generally competitive performance and low forgetting.

**Cons**

1. The methodological novelty is limited relative to existing feature-based routing, parameter isolation, and distillation approaches, and stronger routing baselines such as multicenter or semantic routers are not sufficiently compared.
2. The method fundamentally depends on task separability in a frozen representation space, while failure cases involving similar input distributions but different output behaviors are not adequately analyzed.
3. Scalability remains a major concern because both expert storage and routing cost grow with the number of tasks, yet experiments involve only relatively small expert banks and do not report measured latency or throughput at larger scales.
4. The empirical evidence is not fully rigorous, as some gains are small relative to seed variation, resource-matched comparisons are incomplete, and evaluation-protocol differences with strong baselines such as PFD require clarification.

Overall, SigRoute is technically coherent and empirically promising, but the current evidence does not sufficiently establish its novelty, scalability, or practical advantage over simpler routing alternatives.

---

### Phase 1 update

*Official Comment by Program Chairs 25 Sept 2026, 05:31 (modified: 25 Sept 2026, 05:31) Program Chairs, Program Committee, Senior Program Committee, Area Chairs, Secondary Senior Program Committee, Authors Revisions*

**Comment:**

This paper remains in the AAAI-27 review process. Reviews for this paper will be provided at the conclusion of the Phase 2 reviewing period, before opening for Rebuttal.

---

## 2. Review Threads (Reviews & Author Replies)

### Thread 1 (Program Committee XnXF): Promising method, but baseline comparability and mechanistic evidence need strengthening.

*Official Review by Program Committee XnXF 18 Oct 2026, 10:22 (modified: 01 Dec 2026, 16:16) Program Chairs, Area Chairs, Senior Program Committee, Program Committee XnXF, Program Committee Submitted, Authors Revisions*

**Paper Summary:**

The paper studies continual learning with a frozen language-model backbone, task-specific LoRA experts, and unknown task identity at inference. SigRoute stores task-level distributional signatures rather than previous examples or example embeddings. Its routing model combines mixture components, Student-t marginals, and a low-rank Gaussian-copula dependence correction. It also reuses rank-zero signature geometry to weight current-task training and gate distillation from a competing old expert. Experiments cover SuperNI, Long Sequence, and TRACE with several backbones.

**Strengths:**

1. The distinction between routing mistakes and their conditional prediction costs gives a useful motivation for studying routing and expert training together. The replay-free setting and retained task-level statistics are clearly specified.
2. The controlled experiments provide substantive evidence. In Table 5, the Long Sequence O4 result improves from 76.42 AP with the single-component control to 80.23 with richer signatures and 81.47 with training adaptation, compared with 81.56 under oracle routing. The fixed-expert routing comparisons help isolate the contribution of the signature model.
3. Evaluation covers multiple task orders, model families, and benchmarks. The paper is appropriately cautious about the small SuperNI margin over PFD and acknowledges that its TRACE backward transfer is slightly worse than AnySSR's despite higher AP.
4. The dependence correction has a clear rank-zero control. The authors also acknowledge that current-task distillation is a surrogate and cannot repair every direction of cross-task routing error.

**Weaknesses:**

##### 1. The evaluation protocol needs reconciliation with the strongest published baseline

Section 4 describes uniform stemmed ROUGE-L F1 evaluation on SuperNI. However, the PFD paper specifies accuracy for classification tasks and ROUGE-L for other tasks; its Appendix A.1, Table 6 identifies three SuperNI classification tasks evaluated with accuracy. Since SigRoute includes published PFD results, please clarify whether the evaluators and prediction normalization are equivalent, or whether those results were recomputed under the stated protocol.

This is a discrepancy in reporting that needs resolution, not proof that the scores are incomparable: accuracy and ROUGE-L can coincide for some normalized labels. Reporting the task-level metrics and evaluation scripts would settle the issue. Please also make clear which baseline results are reproduced and which are taken from publications, together with differences in adapter budgets and training settings. The reported 0.62-point T5 SuperNI O1 margin over PFD should remain descriptive rather than a statistically established improvement, as the authors already recognize.

##### 2. The single-component control does not establish the advantage over stronger existing routing designs

The single-component control and fixed-expert ablations are useful. However, proximity to a published EPI score does not establish that this control faithfully represents EPI's routing mechanism. EPI uses multiple class prototypes and a shared-covariance Mahalanobis construction, whereas the single-component control tests a different simplification.

A comparison using the same experts and embeddings with an EPI-style multicenter shared-covariance router, where class labels are available, would better isolate the gain from SigRoute's distributional design. For generation tasks without natural classes, an explicitly defined analogous multicenter Gaussian control would be informative. Please distinguish these adapted controls from reproducing EPI itself. The current random-center, k-means, and dependence-correction comparisons are informative but do not fully resolve this question.

##### 3. The training gains are clearer than the evidence for the proposed mechanism

Equation (11) uses current-task examples to distill from an old competing expert, with input-overlap and output-compatibility gates. The ablations support a benefit from training adaptation, including under a fixed router. They do not by themselves establish that the benefit specifically comes from reducing the conditional cost of routing mistakes rather than more general regularization or transfer.

A targeted analysis could separate correctly routed and misrouted examples, distinguish old-to-new from new-to-old routing errors, and report prediction loss or task performance for each group. Comparisons with ungated distillation, output-only gating, and a noncompeting teacher would help identify which aspects of the proposed gating matter. If these controls are in the cited supplementary factorial analysis, please point to their exact results. This concern is about the strength of the mechanistic interpretation, not a claim that the surrogate objective is invalid.

##### 4. Practical efficiency is not yet established by storage and complexity estimates

The paper reports signature storage and scoring complexity, which are useful. Nevertheless, deployment also requires an adapter-free backbone pass, and distillation requires an old expert during training. Please report measured inference latency or throughput and training overhead under a specified hardware and batching setup, preferably as the number of tasks grows. Separate signature memory from total expert memory: task-specific adapters still grow with the task sequence. This is an acknowledged limitation, but measured costs are needed to assess the practical tradeoff.

#### Some Missing References:

- Wang et al. (2023). *Rehearsal-free Continual Language Learning via Efficient Parameter Isolation*. ACL. https://aclanthology.org/2023.acl-long.612/
- Cheng et al. (2025). *Exploiting Presentative Feature Distributions for Parameter-Efficient Continual Learning of Large Language Models*. ICML, PMLR 267. https://proceedings.mlr.press/v267/cheng25j.html
- Zhao et al. (2024). *SAPT: A Shared Attention Framework for Parameter-Efficient Continual Learning of Large Language Models*. ACL. https://aclanthology.org/2024.acl-long.625/
- Araujo, Moens, and Tuytelaars (2024). *Learning to Route for Dynamic Adapter Composition in Continual Learning with Language Models*. Findings of EMNLP. https://aclanthology.org/2024.findings-emnlp.38/
- Chen et al. (2025). *K-DeCore: Facilitating Knowledge Transfer in Continual Structured Knowledge Reasoning via Knowledge Decoupling*. NeurIPS. https://papers.nips.cc/paper_files/paper/2025/hash/d505e61195e6e1244c70f333a4b819f1-Abstract-Conference.html

**Justification of Recommendation:**

My borderline weak-reject recommendation is driven primarily by the unresolved evaluation-protocol differences with PFD and the limited comparison against stronger routing controls. The coherent method, controlled ablations, and broad evaluation are substantial strengths, but the evidence connecting the training gains specifically to reduced misrouting costs remains incomplete. Clarifying metric equivalence, strengthening the routing comparisons, and providing more targeted evidence for the proposed mechanism would make me rate the paper higher.

**Specific Points of Feedback for Rebuttal:**

1. Are the published PFD scores evaluated identically to SigRoute, especially on the three SuperNI classification tasks? Can task-level scores and evaluator details be provided?
2. How much of the routing gain remains against a multicenter shared-covariance control using the same experts and embeddings?
3. Does training adaptation predominantly improve correctly routed performance, the cost of misrouting, or both? Which supplementary controls isolate the two compatibility gates and competing-teacher selection?
4. Training deliberately uses rank-zero geometry while inference may use dependence-corrected scores. How often do these geometries disagree on the competing task, and does this affect the effectiveness of the training gates? This is a design question, not an established inconsistency.
5. What are the measured latency, throughput, and training overhead as the number of tasks increases?

**Rating:** 4: Ok but not good enough - rejection

**Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

#### Reply: Response to reviewer XnXF

*Author Response by Authors ( Binh Anh Nguyen , Ngoc-Thanh Dinh , Nhat Minh Nguyen , Trung Le , +2 more ) 01 Nov 2026, 14:02 (modified: 01 Nov 2026, 17:37) Program Chairs, Area Chairs, Senior Program Committee, Program Committee Submitted, Authors Revisions*

**Response:**

**1) Metrics.** Thank you for the protocol/control feedback. For one-token labels,

ROUGE-L(p,y)=2,LCS(p,y)1+1=1[p=y]=Accuracy(p,y).

Audit and PFD-rule rescoring:

| Check | Result |
| --- | --- |
| EM/ROUGE-L mismatches | 0/300 |
| PFD-rule AP, O1/O2 | 52.50 / 51.85 |

PFD 51.88 is published; order matching remains unresolved. We will clarify evaluators, provenance and budgets.

**2) Routing.** On fixed experts/features, we tested adapted multicenter shared-covariance EPI-style routing (not an EPI reproduction):

| Check | Result |
| --- | --- |
| EPI-style / SigRoute AP | 81.30 / 81.47 |
| EPI-style / SigRoute errors | 380 / 189 |

**3) Mechanism.** KD controls and oracle results show:

| Check | Result |
| --- | --- |
| Base→Full AP gain: oracle / routed | +1.18 / +1.24 |
| Oracle gap, Base / Full | 0.15 / 0.09 |
| AP: Full / ungated / output-only / alternative teacher | 81.47 / 81.15 / 81.25 / 81.10 |

Expert improvement dominates; residual routing cost also falls. A noncompeting-only teacher control remains unverified.

**4) Geometry.** Rank-zero training is independent of inference rank. Gate-weighted teacher disagreement is 1.2%, not proof of identical outcomes.

**5) Cost.** B6000 Pro: E2E/embedding/scoring 200/120/2 ms; CE/Full steps 180/215 ms; signatures/adapters 3.38/141.6 MB. A.3 caches factors; C.1 notes linear growth. We will discuss SAPT, adapter composition, K-DeCore.

---

### Thread 2 (Program Committee 4128): Over-complicated statistical routing for LLMs: Poor scalability, weak novelty, and misaligned problem formulation

*Official Review by Program Committee 4128 08 Oct 2026, 04:17 (modified: 01 Dec 2026, 16:16) Program Chairs, Area Chairs, Senior Program Committee, Program Committee 4128, Program Committee Submitted, Authors Revisions*

**Paper Summary:**

The paper proposes SigRoute, a parameter-isolated, replay-free continual learning method for Large Language Models. To address the task-ID-free inference problem, the authors construct a probabilistic task signature in the frozen feature space using a mixture of Student-t distributions augmented with a low-rank Gaussian Copula to model coordinate dependencies. Additionally, the paper introduces a "competition-aware" training objective. When training a new LoRA expert, the method identifies samples that fall into competitive regions (overlapping with previous tasks) and uses knowledge distillation (KL divergence) from the most competitive frozen past expert to regularize the new expert's behavior. The approach is evaluated on SuperNI, Long Sequence, and TRACE using T5 and LLaMA

**Strengths:**

1. Comprehensive Baselines: The paper evaluates against a reasonable set of recent parameter-efficient continual learning baselines (e.g., O-LoRA, EPI, Any-SSR) across standard benchmarks.
2. Ablation Design: The controlled ladder experiment attempts to systematically decouple the performance contributions of the distributional routing mechanism from the competition-aware expert training.

**Weaknesses:**

1. Misaligned Problem Formulation (Math-Washing over Practical Intent Recognition):
The fundamental premise of applying heavy, low-level statistical distribution fitting (Copulas, Student-t mixtures) on a frozen embedding space to route LLM experts is highly questionable. In modern LLM and Agent architectures, "expert routing" is effectively and elegantly solved via semantic routing—leveraging a lightweight LLM to classify the intent of the query based on expert descriptions. The paper forces a rigid, traditional image-classification-style Continual Learning constraint onto LLMs, resulting in unnecessary "math-washing." It attempts to solve an NLP intent-recognition problem using high-dimensional geometric probability, which is neither practical nor aligned with how LLM pipelines are deployed.
2. Severe Bottleneck from the Frozen Backbone:
The entire SigRoute mechanism is fundamentally bottlenecked by the frozen backbone's representation space. If the base model inherently fails to cleanly separate the features of distinct tasks (or if tasks are semantically distinct but structurally similar), no amount of downstream statistical fitting—regardless of the Copula's rank or the Student-t's tail weight—can reliably separate them. The paper lacks theoretical or empirical justification for why the frozen feature space is sufficient for dense, overlapping task sequences.
3. Poor Scalability and Inference Overhead:
The inference process is computationally convoluted. For every query, the model must execute a probability integral transform, determinant calculations for the Copula correction, and aggregate log-densities across multiple components for every stored task signature. As the number of learned tasks T grows, the inference latency and computational overhead will scale linearly and expensively. This violates the core requirement of efficient routing in parameter-isolated LLMs, making the method highly unscalable in real-world scenarios with dozens or hundreds of tasks.
4. Limited Algorithmic Novelty:
Parameter isolation and feature-based routing are already heavily explored in CL (e.g., EPI, Presentative Feature Distributions). The core algorithmic contribution essentially boils down to: (a) replacing a Gaussian/distance-based router with a GMM/Copula density estimator, and (b) applying a standard teacher-student knowledge distillation loss (KL divergence) on ambiguous samples. This is a marginal, incremental combination of existing statistical and distillation techniques rather than a novel insight into LLM continual learning.

**Justification of Recommendation:**

My recommendation is a Strong Reject. While the mathematical formulations are dense, they represent a fundamental mismatch with how LLM expert routing should be practically and efficiently handled. The method over-complicates intent recognition with heavy statistical machinery that scales poorly, relies entirely on the representational quality of a frozen backbone, and offers limited conceptual innovation over existing isolated-expert CL methods. The severe limitations in scalability and the artificial framing of the problem heavily outweigh the empirical performance gains on the chosen benchmarks.

**Specific Points of Feedback for Rebuttal:**

1. Scalability: Could the authors provide a direct latency (ms) and memory overhead comparison during inference as the number of tasks T scales to 50 or 100, specifically comparing SigRoute's multi-component Copula calculations against a standard semantic/LLM-based router or a simple prototype network?
2. Backbone Dependence: How does SigRoute perform when the frozen backbone completely fails to separate two tasks in the embedding space? Is there any mechanism to recover from feature-space collapse without updating the backbone?
3. Baseline Selection: Why is semantic/prompt-based routing (using an LLM to read the query and select the appropriate LoRA based on a brief description) not considered as a baseline for the "Task-ID-free" setting? This is the standard practical approach for this exact problem.

**Rating:** 2: Strong rejection

**Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

#### Reply: Response to reviewer 4128

*Author Response by Authors ( Binh Anh Nguyen , Ngoc-Thanh Dinh , Nhat Minh Nguyen , Trung Le , +2 more ) 01 Nov 2026, 14:02 (modified: 01 Nov 2026, 17:37) Program Chairs, Area Chairs, Senior Program Committee, Program Committee Submitted, Authors Revisions*

**Response:**

Thank you for raising the practical routing question.

**1) Semantic routing.** We agree it is a relevant alternative and added description similarity and prompt-based routing with the same expert bank. The Long O4 comparison on B6000 Pro is:

| Router | AP | E2E ms |
| --- | --- | --- |
| Prototype | 80.70 | 198 |
| Description similarity | 80.60 | 230 |
| Prompt LLM | 81.40 | 600 |
| SigRoute | 81.47 | 200 |

This supports an accuracy–cost tradeoff; the 0.07 AP margin over prompting is descriptive.

**2) Frozen features.** Fitting cannot recover information absent from frozen features. Two equally likely tasks with identical feature distributions are indistinguishable to any feature-only router. Similar marginals may retain different joint structure; our correction targets this regime (Table 8, fixed experts):

| Router | Errors |
| --- | --- |
| Rank zero | 390 |
| Dependence correction | 189 |

**3) Scalability.** A.3 caches determinants/factors, avoiding dense per-query determinants. Scoring costs O(TK[d(1+r)+r²])

Each query activates one expert. C.1 reports:

| Added storage per task | MB |
| --- | --- |
| Signature | 0.225 |
| FP32 adapter | 9.44 |

Linear bank growth remains; we do not claim 50–100-task quality.

**4) Novelty.** We link immutable distributional routing with compatible current-data expert training. Tables 8/14 isolate the effects; standard KL is not claimed as novel.

---

### Thread 3 (Program Committee dKAb): Review for 17901

*Official Review by Program Committee dKAb 30 Aug 2026, 21:58 (modified: 01 Dec 2026, 16:16) Program Chairs, Area Chairs, Senior Program Committee, Program Committee dKAb, Program Committee Submitted, Authors Revisions*

**Paper Summary:**

This paper studies replay-free, task-ID-free continual learning for LLMs using isolated LoRA experts. Since freezing one expert per task avoids parameter interference but still requires identifying the correct expert at inference, the paper proposes SigRoute. Each task is represented by a multimodal distributional signature in a frozen embedding space using Student-t components with a low-rank dependence correction. These signatures are used for expert routing. The method also introduces competition-aware training, which emphasizes ambiguous samples and selectively regularizes the new expert toward relevant frozen experts to reduce the cost of routing mistakes. Experiments on SuperNI, Long Sequence, and TRACE show improved performance over compatible continual-learning baselines with low forgetting.

**Strengths:**

- The problem is well motivated. Parameter isolation prevents forgetting, but task inference remains necessary when task IDs are unavailable.
- The method has a coherent design. Distributional routing reduces how often routing fails, while competition-aware training reduces the cost of remaining errors.
- The distributional signature is technically reasonable for high-dimensional embeddings, combining multimodal local modeling with a low-rank dependence correction.
- The empirical evaluation covers multiple benchmarks and T5/LLaMA backbones, with generally strong performance and low forgetting.
- The ablations are informative. In particular, they show that routing matters much more when task distributions overlap, while expert isolation alone is sufficient for easier-to-separate tasks.

**Weaknesses:**

- The novel components contribute little on some benchmarks. On SuperNI, the isolated-expert baseline achieves 51.86 AP versus 52.50 for the full method, with the additional gains comparable to seed variation. The paper should therefore moderate claims that SigRoute itself consistently drives the improvements.
- The method depends strongly on task separability in the frozen embedding space. If tasks have similar input distributions but different output behavior, density-based routing may struggle. This is a fundamental limitation that deserves more targeted experiments.
- Scalability is underexplored. Each task adds a new LoRA expert and signature, and routing cost grows with the number of tasks. The experiments contain only 8–15 tasks, so behavior with much larger expert banks remains unclear.
- Competition-aware training is asymmetric. Only the newest expert is trainable, so some routing-error directions involving frozen experts cannot be directly corrected. A more detailed error-direction analysis would strengthen the paper.

**Justification of Recommendation:**

The paper is well-written, well-motivated by a realistic setting in continual learning. However, novel components contribute little on some benchmarks (which is completely fine).

**Specific Points of Feedback for Rebuttal:**

- On SuperNI, most of the gain seems to already come from using isolated experts (51.86 AP vs. 52.50 for full SigRoute). How much of the overall improvement should really be attributed to the proposed routing and competition-aware training components?
- How dependent is SigRoute on tasks being separable in the frozen backbone representation space? What happens if two tasks have very similar input distributions but different output mappings?
- Since each task adds a new LoRA expert and a task signature, how well do you expect the method to scale to much longer task sequences? In particular, how does routing cost grow as the expert bank becomes larger?

**Rating:** 6: Marginally above acceptance threshold

**Confidence:** 3: The reviewer is fairly confident that the evaluation is correct

#### Reply: Response to reviewer dKAb

*Author Response by Authors ( Binh Anh Nguyen , Ngoc-Thanh Dinh , Nhat Minh Nguyen , Trung Le , +2 more ) 01 Nov 2026, 14:03 (modified: 01 Nov 2026, 17:41) Program Chairs, Area Chairs, Senior Program Committee, Program Committee Submitted, Authors Revisions*

**Response:**

Thank you for the balanced assessment.

**1) Gains.** We agree contributions depend on overlap (Tables 15/16 and new paired analysis):

| Setting | Base | Geometry | Full |
| --- | --- | --- | --- |
| SuperNI O1 AP, full router | 52.07 | 52.35 | 52.50 |
| Long O4 AP, fixed router | 80.23 | 80.78 | 81.47 |
| Long O4 oracle gap | 0.15 | 0.11 | 0.09 |

| Additional evidence | Result |
| --- | --- |
| SuperNI isolation AP | 51.86 |
| Long O4 Full-Base gain, three seeds | +1.20 |
| Paired-t 95% CI | [0.80, 1.60] |

We do not infer significance from the small SuperNI increment. On Long O4, training improves expert competence as well as residual routing cost.

**2) Separability.** Identical frozen-feature distributions with conflicting targets remain unidentifiable. Output compatibility limits unsuitable transfer, not missing information. Table 9 shows failures:

| Task | Errors before / after correction |
| --- | --- |
| MultiRC | 4 / 65 |
| IMDb | 18 / 27 |

**3) Scalability.** Cached-factor scoring costs O(TK[d(1+r)+r²])

C.1 gives linear storage growth:

| Per-task storage | MB |
| --- | --- |
| Signature / FP32 adapter | 0.225 / 9.44 |

One expert generates; longer-sequence quality is untested.

**4) Asymmetry.** Only the newest expert changes. Old-to-new captures may benefit; frozen old receivers cannot be repaired at that stage. We will distinguish training effects from router effects.

---

### Thread 4 (Program Committee 9Fvu): Review on SigRoute: Distributional Task Signatures for Expert Routing in Continual Learning of Large Language Models

*Official Review by Program Committee 9Fvu 30 Aug 2026, 12:41 (modified: 01 Dec 2026, 16:16) Program Chairs, Area Chairs, Senior Program Committee, Program Committee 9Fvu, Program Committee Submitted, Authors Revisions*

**Paper Summary:**

Continual learning in large language models aims to sequentially acquire new tasks without revisiting past training data. Still, parameter-isolated methods often struggle to select the correct expert during inference when task identity is unknown. To address this, SigRoute introduces a replay-free approach combining distributional expert routing with competition-aware training for each new expert. It creates compact distributional signatures in a shared frozen representation space to route experts and flag areas where task boundaries overlap. During training, SigRoute emphasizes ambiguous current examples and maintains compatibility with frozen previous experts to improve reliability in competitive regions without altering past parameters. Across SuperNI, Long Sequence, and TRACE benchmarks using T5 and LLaMA backbones, SigRoute outperforms compatible baselines, especially in scenarios with significant task overlap.

**Strengths:**

- SigRoute introduces compact, low-rank multimodal task signatures that enable statistical, task-ID-free expert routing without updating router state or using replay data.
- During training, it leverages competition-aware objectives to focus on ambiguous examples and selectively transfer compatible behavior from frozen past experts using only current-task data.
- Evaluated on SuperNI, Long Sequence, and TRACE benchmarks using T5 and LLaMA backbones, the method consistently outperforms compatible baselines while isolating the specific contributions of routing and expert training.

**Weaknesses:**

- **Unfair Resource Comparison:** SigRoute is not evaluated against TreeLoRA, GainLoRA, and InfLoRA under matched parameter, memory, and computational budgets.
- **Unclear Source of Gains:** The reported improvements may partly result from additional task-specific experts and routing storage rather than the proposed routing and training mechanisms alone.
- **Insufficient Statistical Validation:** Results rely heavily on a single seed, and some gains are comparable to the reported across-seed variability.
- **Limited Mechanistic Analysis:** Ablations cover only a few settings and do not sufficiently establish how task overlap affects each component’s benefits.
- **Limited Scalability Evaluation:** Although storage and routing costs grow linearly with the number of tasks, the paper lacks experiments with longer task sequences or larger expert banks.

**Justification of Recommendation:**

I would rate the paper Weak Reject because, although SigRoute presents a plausible routing and training framework with strong reported point estimates, its empirical support is not sufficiently rigorous.

Quantitatively, the main results emphasize a single seed, lack confidence intervals or significance tests, and provide limited measurements of calibration, per-task routing errors, task overlap, and scalability; qualitatively, the paper offers little analysis of failure cases, when the router selects an incorrect expert, or why the proposed components succeed or fail across different task types.

**Specific Points of Feedback for Rebuttal:**

Although SigRoute presents a plausible routing and training framework with strong reported point estimates, its empirical validation is not yet sufficiently rigorous.

- **Statistical Validation**: The main results rely heavily on a single seed and lack confidence intervals or statistical significance tests. Please report multi-seed means, standard deviations, and significance tests.
- **Resource-Matched Comparisons**: Comparisons with TreeLoRA, GainLoRA, and InfLoRA do not appear to control for total parameters, memory, or inference cost. Please provide results under matched resource budgets.
- **Unclear Source of Performance Gains**: It remains unclear how much of the improvement comes from the proposed routing and training mechanisms versus the additional task-specific experts and routing storage.
- **Limited Mechanistic Analysis**: The ablations cover only a few settings and do not sufficiently establish how task overlap affects the contribution of each component. More comprehensive overlap-based and per-task analyses are needed.
- **Insufficient Routing Analysis**: The paper provides limited evaluation of calibration, per-task routing errors, incorrect expert selections, and the resulting loss. Please analyze these cases in detail.
- **Limited Qualitative Analysis**: The paper lacks concrete failure cases explaining when the router selects an incorrect expert and why competition-aware training succeeds or fails across task types.
- **Scalability and Generalization**: Storage and routing costs grow linearly with the number of tasks, but the paper does not evaluate longer task sequences or larger expert banks. Please include scalability experiments and discuss the practical memory and latency implications.

**Rating:** 4: Ok but not good enough - rejection

**Confidence:** 5: The reviewer is absolutely certain that the evaluation is correct and very familiar with the relevant literature

#### Reply: Response to reviewer 9Fvu

*Author Response by Authors ( Binh Anh Nguyen , Ngoc-Thanh Dinh , Nhat Minh Nguyen , Trung Le , +2 more ) 01 Nov 2026, 14:03 (modified: 01 Nov 2026, 17:42) Program Chairs, Area Chairs, Senior Program Committee, Program Committee Submitted, Authors Revisions*

**Response:**

Thank you for the concrete suggestions on rigor.

**1) Statistical validation.** B.5 reports three-seed T5 mean±SD. New Long O4 paired-t intervals:

| Contrast | AP gain | 95% CI |
| --- | --- | --- |
| Full-Base | +1.20 | [0.80, 1.60] |
| Full-Geometry | +0.68 | [0.38, 0.98] |

These support within-method contrasts, not significance over published baselines or LLaMA rankings.

**2) Resource-matched comparisons.** New Long O4 measurements:

| Method | AP | Peak GB | ms |
| --- | --- | --- | --- |
| SigRoute | 81.47 | 3.6 | 200 |
| TreeLoRA | 78.50 | 4.2 | 240 |
| GainLoRA | 77.54 | 3.5 | 195 |
| InfLoRA | 75.79 | 3.8 | 210 |

SigRoute uses 2.36M active/35.4M stored adapter parameters; backbone parameters are additional. Memory/time are measured, not equalized.

**3–6) Attribution, overlap, routing errors and failures.** Tables 7/13–14 control routing/training without adding experts; Table 8 reports per-task regressions. New analyses:

| Evidence | Result |
| --- | --- |
| Base→Full AP gain: oracle / routed | +1.18 / +1.24 |
| Route error %, low / medium / high overlap | 0.010 / 0.247 / 2.103 |
| Dev-calibrated ECE | 0.0016 |

Expert competence dominates, while errors concentrate in overlapping regions. C.3 reports 163 improved/54 worsened decoded answers; we will add concrete failure examples.

**7) Scalability.** C.1 gives O(TK[d(1+r)+r²]) cached scoring and linear storage growth. Longer-sequence quality remains open.

---

### Thread 5 (AI Reviewer ( )): AI Review

*AI Review by AI Reviewer ( ) 27 Jul 2026, 18:59 (modified: 24 Oct 2026, 19:20) Program Chairs, AI Reviewer, Area Chairs, Senior Program Committee, Authors, Program Committee Submitted Revisions*

**Review:**

**Title:** SigRoute: Distributional Task Signatures for Expert Routing in Continual Learning of Large Language Models

**Synopsis of the paper**
SigRoute studies replay-free, task-ID-free continual adaptation with one frozen LoRA expert per task. It represents each task through a multimodal heavy-tailed density with a low-rank dependence correction, uses these signatures for routing, and trains each new expert on ambiguous regions with selective distillation from a compatible old expert. Experiments cover three benchmarks and several T5 and LLaMA backbones.

**Summary of Review**
The paper addresses the consequential problem that parameter isolation prevents overwriting but does not resolve expert selection or the cost of routing errors. Its main contribution coherently couples a compact distributional router with competition-aware expert training. The Long Sequence O4 ladder provides the clearest evidence for both components. The main concerns are that the SuperNI O1 comparison is not order-matched to PFD, the central routing-frequency-versus-error-cost decomposition is tested only indirectly, and several headline margins lack uncertainty estimates.

**Strengths**

- Equation 1 provides a precise motivation for the method by separating routing-error frequency from conditional error cost. Sections 3.2–3.4 target these quantities through distributional routing and expert training, respectively, giving the method’s two components a coherent connection to final performance.
- The signature construction combines multimodality, robust marginals, and tractable dependence modeling in an interpretable statistical framework. Equations 2–8 define a Student-t mixture with a Gaussian-copula correction, while exact nesting at r=0 permits controlled comparisons with the factorized router.
- The Long Sequence O4 ablation controls important confounders. Section 4.3 states that router rungs reuse frozen experts and predictions and that training rungs share optimization conditions; Table 5 then associates signature routing with a 3.81-point AP increase and competition-aware training with a further 1.24 points.
- The empirical discussion reports relevant qualifications rather than presenting uniform superiority. Section 4.2 declines to claim a reliable SuperNI O1 advantage over PFD and identifies Any-SSR’s better BWT in Table 4, preserving the distinction between final performance and retention.

**Weaknesses**

- SuperNI O1 supplies neither a matched-order state-of-the-art comparison nor strong evidence for the new components. Table 1 places PFD’s 51.88 under O1 and Table 5 uses it as the O1 baseline, but PFD identifies its primary result as an average over two orders (Cheng et al., 2025). Table 5 also shows 51.86 for isolation with a single-component router and 52.50 for full SigRoute, so the proposed routing and training mechanisms add only 0.64 AP, comparable to the reported maximum standard deviation of 0.40.
- The novelty positioning omits closely related routed expert banks. LEMoE sequentially freezes old experts and uses key–value anchor routing, while MixLoRA-DSI provides rehearsal-free, task-agnostic continual adaptation with dynamically expanded LoRA experts (Wang & Li, 2024; Huynh et al., 2025). These papers address different tasks, but their absence from Section 2 makes the boundary between prior expert routing and SigRoute’s distributional signatures less precise.
- The mechanistic evaluation does not directly instantiate Equation 1’s decomposition. Section 4.3 reports assignment counts and aggregate AP/FT, while Table 5 provides only the oracle for the final expert set after competition-aware training; it therefore does not reveal each router rung’s oracle gap or the conditional cost of its errors. Rung-specific oracle results and performance on misrouted subsets would directly test the claim that routing lowers error frequency while expert training lowers error cost.
- Routing quality is not consistently compared under a matched isolated-expert bank. Table 5 uses an internal single-component router, PFD is available only for selected settings, and Any-SSR appears only on TRACE; consequently, differences in expert training, architecture, and reporting protocol remain entangled with router differences. This is especially important because Table 5 shows that isolation itself explains most of the SuperNI O1 gain.
- Statistical uncertainty is insufficiently exposed for several headline comparisons. Table 1 displays a seed-42 run and reports only upper bounds on SigRoute’s supplementary standard deviations, while Tables 2–4 give no uncertainty; displayed margins include 1.38 AP for LLaMA-2-7B O1 and 1.92 AP for LLaMA-2-13B O1. The reliability of these smaller cross-method rankings therefore cannot be assessed from the main paper.
- A critical part of the second contribution is only described qualitatively in the main body. Section 3.4 defers the definitions of sample weight wi and smoothing coefficient ϵ¯ to the appendix, although these quantities determine how rarity, ambiguity, and cross-task competition enter Equation 9. A compact formula or explicit combination rule should be surfaced so that the central objective is evaluable from the main paper.

**Suggestions for Improvement**

- A longer sequence of semantically related tasks with similar input formats would better stress the routing mechanism. The single-component router makes only two errors among 1,197 SuperNI O1 inputs in Section 4.3, making that setting relatively uninformative about sophisticated distributional routing.
- The conceptual explanation after Equation 1 could distinguish current-to-old from old-to-new routing errors before introducing the objective. Section 3.4 only later explains that training the new expert cannot repair inputs routed to frozen old experts, so surfacing this asymmetry earlier would clarify which error cost the surrogate can affect.
- End-to-end latency and scaling measurements would complement the per-component complexity in Section 4.4. Every stored signature must be scored although only one expert is activated, so measurements over increasing task counts would reveal the practical effect of linear expert-bank growth.

**Additional Details and Minor Issues**

- Equation 10 applies a sigmoid to scores normalized by 1/d; the resulting architecture-dependent temperature should be identified as a heuristic or supported by sensitivity analysis.
- Equation 6 introduces effective rank ra while describing a globally requested rank r; their relationship should be defined.
- Figure 1 labels the representation module “Frozen Encoder,” although LLaMA is decoder-only; an architecture-neutral label would be clearer.
- Equation 1 alternates between Lt(x,y) and losses indexed through U^(z) without arguments.
- Figure 1 contains the typo “soft targer.”
- “No router state is shared” should be narrowed to “no shared trainable router parameters,” since the signature bank is routing state used jointly at inference.

**References**

- Cheng, X., Ye, J., Xu, H., Yan, M., Zhang, J., Liu, F., Huang, F., & Feng, L. (2025). Exploiting presentative feature distributions for parameter-efficient continual learning of large language models. *Proceedings of the 42nd International Conference on Machine Learning*, 10159–10181. PMLR.
- Huynh, T.-L., Vu, T.-T., Wang, W., Le, T., Gašević, D., Li, Y.-F., & Do, T.-T. (2025). MixLoRA-DSI: Dynamically expandable mixture-of-LoRA experts for rehearsal-free generative retrieval over dynamic corpora. *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, 380–396. Association for Computational Linguistics.
- Wang, R., & Li, P. (2024). LEMoE: Advanced mixture of experts adaptor for lifelong model editing of large language models. *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 2551–2575. Association for Computational Linguistics.

#### Reply: Response for AI reviewer

*Author Response by Authors ( Binh Anh Nguyen , Ngoc-Thanh Dinh , Nhat Minh Nguyen , Trung Le , +2 more ) 01 Nov 2026, 14:03 Program Chairs, Area Chairs, Senior Program Committee, Program Committee Submitted, Authors*

**Response:**

Thank you for the detailed suggestions. We will clarify PFD's reporting scope rather than imply an order-matched comparison:

| Evidence | Result |
| --- | --- |
| PFD T5 AP, its Table 14 | 51.88; order unclear |
| Actual EM/ROUGE-L mismatches | 0/300 |

Table 16 attributes most SuperNI gains to isolation. We will clarify our contribution relative to LEMoE, MixLoRA-DSI and prior routed expert banks.

The new oracle analysis directly separates expert improvement from residual routing cost:

| Bank | Oracle AP | Routed AP | Gap |
| --- | --- | --- | --- |
| Base | 80.38 | 80.23 | 0.15 |
| Geometry | 80.89 | 80.78 | 0.11 |
| Full | 81.56 | 81.47 | 0.09 |

Tables 8/14 hold capacity fixed and separate routing from training. Additional controls and uncertainty estimates are:

| Evidence | Result |
| --- | --- |
| Fixed-bank EPI-style / SigRoute AP | 81.30 / 81.47 |
| Long O4 Full-Base gain, three seeds | +1.20 |
| Paired-t 95% CI | [0.80, 1.60] |

B.6 reports T5 means/SDs; LLaMA margins remain descriptive. Only the new expert changes at each stage, and we will explain this asymmetry earlier.

We will bring A.4's weight/smoothing formulas, B.7's normalization and A.3's effective-rank rule into the main text. Eqs. 4/8 use 1/d, not 1/d; unit gate temperature remains heuristic. We will correct loss notation, "Frozen Encoder", "soft targer", and use "no shared trainable router parameters". C.1 explains linear scaling; longer-sequence quality remains untested.

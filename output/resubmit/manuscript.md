# SigRoute · Draft for revision

**Working title**  
**SigRoute — When Does Adding a LoRA Expert Change an Existing Answer?**

Editorial note. The opening below uses a motivating example. Before using the empirical counts in a submission, confirm row identities, selected experts, and checkpoint provenance. The [evidence note](evidence.md) states the scope of the exploratory measurements. The compact method section describes the submitted model. The last section is an experiment proposal.

## Introduction

Consider a continual learner that already handles movie reviews. It answers *Bad* for a negative review. After the system adds a specialist for shopping reviews, the same query receives *negative*. The sentiment is consistent, yet the response violates the requested label set. A restaurant review routed to the same specialist may remain correct because the two tasks use the same five labels. Freezing every previously trained adapter leaves both outcomes possible.

We study sequential adaptation with known task boundaries during training and no explicit task identifier at inference. Each task contributes a LoRA expert to a frozen language model. The learner retains the experts and aggregate task statistics, discards previous examples and their embeddings, and selects one expert per query. Instructions are available to the system. In this setting, preserving an adapter keeps its own predictions stable under fixed decoding, while the system can still change which adapter serves a query.

Prior work offers several ways to make that choice. [EPI](https://aclanthology.org/2023.acl-long.612/) compares representations with class prototypes using a shared covariance. [PFD](https://proceedings.mlr.press/v267/cheng25j.html) selects adaptation blocks using feature distributions, and [Any-SSR](https://openaccess.thecvf.com/content/ICCV2025/papers/Tong_Any-SSR_How_Recursive_Least_Squares_Works_in_Continual_Learning_of_ICCV_2025_paper.pdf) learns an analytic router. Studies of [lifelong model editing](https://aclanthology.org/2024.emnlp-main.149/) have examined routing consistency over time. Evidence from [multimodal instruction tuning](https://arxiv.org/abs/2608.01437) also shows how recognizable templates can simplify task identification. In a language model with a growing bank of isolated experts, these observations raise two practical questions. Which changes in expert selection actually change answer quality? Can training the incoming expert improve the answers it will serve when only current-task examples are available?

A useful constraint follows from keeping each expert's routing score fixed. When a new expert enters the bank, an existing query either keeps its previous winner or moves to the new expert. In the second case we can identify the exact model that previously served the query, even if that model was already different from the task's own expert. This distinction gives us a direct evaluation of what the system gained or lost at one update. It also identifies the limit of an intervention on the incoming expert. A current query sent to a frozen predecessor cannot benefit directly from changing the incoming expert.

SigRoute uses a distributional signature of each task in a shared representation space. At inference, these signatures select an expert. During training, they identify a competing predecessor on a current example. We use its predictions as a regularizer to the extent that it supports the current target. This is a proxy for behavior in regions of competition. Prior examples are unavailable, so target support on a new example cannot establish how the new expert would answer an old query. We therefore measure expert quality with the task identity supplied, the effect of selection with the expert bank held fixed, and changes in predictions across consecutive stages.

## Contribution statements to retain after the corresponding tests

- We characterize changes in task-ID-free generation after an expert is added, tracking both harmful and beneficial changes and distinguishing violations of the output format from errors within a valid answer set.
- We use a common bank of immutable task statistics to select an expert at inference and to identify a competing predecessor for current-data training. We isolate the contributions of competitor selection and target support.
- We compare routing and expert training under fixed banks, matched inputs, and controlled changes in instruction wording. We report the costs of feature extraction, selection, and expert storage separately.

## Method · compact description of the submitted configuration

### Setting and evaluation

After task t, inference selects the highest scoring expert among the first t tasks. We break ties in favor of the earlier expert. The backbone, each completed LoRA, and each completed signature are fixed. No shared trainable router parameters are updated. A separate evaluator can revisit held-out old examples for measurement. Their inputs, predictions and labels are unavailable to the learner.

For a higher-is-better per-example score, the change on old inputs at step t equals the fraction that switch experts times their mean score change conditional on switching. Use zero total change for an empty switch set. Compute this within each old task before averaging across tasks. This statement assumes fixed inputs, reference answers, expert predictions and decoding. We report gains and losses separately to expose cancellation. The task-ID reference provides a second comparison at fixed time and may score below the selected expert.

### Distributional signatures

We embed the current task's training prompts with the adapter-free backbone and partition them by k-means into at most five components, setting the count to the integer part of the sample size divided by five, clipped to the range one through five. A component stores its empirical mass, mean, regularized coordinate scales and degrees of freedom. A low-rank correlation factor captures within-component dependence. Each task score is a mixture log density per coordinate.

$$
S_u^{(r)}(z)=d^{-1}\log\sum_m \pi_{um}\,p_{um}^{\rm diag}(z)\exp\bigl(\delta_{um}^{(r)}(z)\bigr).
$$

The diagonal density is a product of Student-t densities. The correction is a Gaussian copula log density evaluated after a probability integral transform using the fitted Student-t CDF and a standard normal inverse CDF. At rank zero the correction vanishes. At inference the requested rank is eight, limited to the smaller of the requested rank, component size minus two, and feature dimension minus one, with zero rank for fewer than three rows. We cache the small inverse factors and log determinants. Appendix A specifies variance estimation, numerical safeguards, factor estimation and the efficient score. Appending a signature leaves every previous score unchanged. We retain one LoRA and one signature per task.

### Training the incoming expert

We use rank-zero scores throughout training. This choice separates the training signal from the dependence correction used at inference. For example i, the previous task with the highest rank-zero score supplies the candidate teacher. Call it j. The competition weight is the sigmoid of the old score minus the current score, both normalized by dimension. We use unit temperature. For the first task the competition weight is zero and there is no teacher.

The supervised loss emphasizes rare components and ambiguous inputs. For each sample, take the larger of the competition weight and the normalized entropy of its current-task component responsibilities, using zero entropy for a single component. Call this quantity b. Add 10⁻⁸ to the mass of the component with the highest responsibility, raise the result to the power −0.6 and clip the result to [0.5, 3]. Multiply by 1+b, divide by the microbatch mean, average the resulting weight with one, and clip again to [0.5, 3]. Label smoothing is 0.05 times the mean b in the microbatch. Sum the weighted token-mean cross-entropies of the examples and divide by the sum of their weights.

The teacher is used only if its coverage of the current signature is at least 0.8. Coverage averages the best old-component overlap for each current component, weighted by its current mass. Component overlap uses the exponential of the negative per-coordinate Bhattacharyya distance between diagonal Gaussian approximations. We specify the component-pair set in the implementation appendix. A rejected teacher is skipped without reassignment. For the eligible set G, the loss is

$$
L_t=L_{\rm supervised}+\frac{0.5}{|G|}\sum_{i\in G}c_i\,\kappa_i\,D_{\rm KL}^{\rm token}(f_{j_i}\Vert f_t).
$$

Here c is the competition weight and κ is the geometric mean of teacher probabilities for the current gold tokens under teacher forcing. The KL averages non-padding target positions under the same gold prefixes. An empty G contributes zero. One example uses at most one previous expert. A batch may invoke several. Only the incoming LoRA is updated. After training, we freeze it and discard temporary current-task information.

## One revision to test before changing the method text

**Hypothesis.** A competing teacher is most useful on the side of the boundary served by the incoming expert. The submitted sigmoid gives high weight even to examples that the old expert wins decisively. In that case the incoming expert does not serve the example. Evaluate whether restricting the regularizer to the receiving side improves the tradeoff.

1. Use the same signature score for training and inference in a separate run. Fix the signature family before comparing training objectives.
2. For every current example, compute the winner immediately before and immediately after inserting the new signature. The previous winner is the only candidate teacher. Use the new expert's supervised loss on every example.
3. In the experimental arm only, apply the existing regularizer where the new expert wins. Keep coverage, competition, gold support and the original normalization initially. Compare against a control with identical scoring and no winner restriction. Report eligibility, aggregate KL strength and coverage of held-out current examples. Check whether the effect persists when KL strength is matched.
4. Separately remove the supervised weighting package and test whether the coverage threshold is necessary. Avoid attributing a joint change to one component. If a simpler branch survives, rewrite the method and replace its result tables with its own runs.

If the restriction is nearly always true, drop it. If the full method only raises task-ID performance, describe the effect as better expert training. Claims about protection of earlier answers require results on the actual switched inputs, relative to the previous winner, with the other experts held fixed.

# Inherit the Kernel, Not the Starting Point: What a Frozen LoRA Passes On in Parameter-Isolated Continual Learning

Dec 29, 2026 · @Chien · draft, experiments section intentionally blank

## Abstract

Parameter-isolated continual learning attaches one frozen low-rank adapter (LoRA) to a pretrained language model for every task, which removes forgetting by construction. What stays open is forward transfer: what does a frozen adapter pass on to a later task, and how should a new adapter use it? Current answers reuse earlier adapters as a starting point or look for shared subspaces among adapter weights, and recent evidence shows that the gains appear early in training and are gone by its end. We explain this pattern and derive a remedy. In a linearised view of fine-tuning, an earlier task can enter a new one through three channels only: the starting function, the tangent kernel, and frozen features. We prove that the starting-point channel is transient. Its effect on the training set decays exponentially along every kernel eigendirection, and its effect at test points is bounded by a quantity that shrinks as labels are added. The kernel channel instead decides which target modes are learnable at a given label budget, so its effect survives to the end of training. We then show that a LoRA trained on a short budget is a random sketch of the accumulated task gradient, ΔW = −η Ḡ AᵀA, so the input-side factor of its kernel is the random seed and not the task. In a pilot on T5-Large, the row space of the learned update is 97% determined by the seed and 1% by the task. This locates the persistent channel inside the adapter: the down-projection A. We propose Kernel Inheritance (KIN). KIN stores, for each finished task, a low-rank label-conditioned gradient moment taken at the shared backbone. For a new task it scores the stored moments against the few-label gradient with a chance-corrected alignment whose sign is robust to gradient noise, and it builds the frozen A of the new adapter from a shrinkage estimate that denoises the target gradient inside the inherited subspace while reserving rank for directions the library lacks. Isolation is untouched, so forgetting stays at zero. A spectral diagnostic computed from the same labels decides whether the task needs a new adapter at all. **\[Results sentence to be written after the experiments: benchmarks, backbones, label budgets, gains over target-only gradient initialisation, warm start and frozen-source readout.\]**

## 1 Introduction

A language model that is deployed for years meets tasks one after another, and it should learn each new task without losing the old ones and without storing their data. A simple and increasingly common design keeps the pretrained backbone frozen, trains one low-rank adapter (LoRA; Hu et al., 2022) per task, freezes it, and selects an adapter at inference with a router (Razdaibiedina et al., 2023; Wang et al., 2023; Zhao et al., 2024). Because no trained parameter is ever overwritten, forgetting can only come from routing errors. The design therefore splits continual learning into two questions. The first is routing. The second, which this paper studies, is forward transfer: a new task arrives with few labels, a library of frozen adapters already exists, and we ask what those adapters can pass on.

The prevailing answers treat the library as a source of starting points or of weight subspaces. A new adapter is initialised from an earlier one, a selector picks which one, or the weight matrices of earlier adapters are stacked and decomposed to obtain a shared basis (Fisch et al., 2023; Ostapenko et al., 2024; Kaushik et al., 2025; 2026). Two observations make these answers unsatisfying. First, the measured benefit of reuse is a benefit in speed. Fisch et al. (2023) report it as area under the learning curve, and Tabrizian et al. (2026) find that most of the gain arrives within the first few dozen steps, that the final test score does not improve, and that reusing a random earlier adapter recovers most of what the best selection policy achieves. Second, it is unclear that the weights of a short-trained adapter carry a task subspace at all. In our pilot, two adapters trained on different tasks from the same seed share 97% of their row space, while two adapters trained on the same task from different seeds share 1%, which is the chance level.

We argue that both observations have one cause and one remedy. The cause becomes visible in a linearised model of fine-tuning, where the trained predictor is the starting function plus a correction determined by the tangent kernel and the labels. An earlier task can influence this predictor through exactly three channels: it can change the starting function, change the kernel, or add frozen features. We show that the first channel is transient: the data overwrite an inherited starting point along every direction the kernel can learn, exponentially fast on the training set, and what is left at test points is bounded by a quantity that shrinks with every added label (Proposition 1). The second channel behaves differently. The kernel fixes which components of the target function are learnable at a given label budget (Bordelon et al., 2020; Canatar et al., 2021; Simon et al., 2023), so an inherited kernel changes the converged predictor and not only the path to it. Warm starts and adapter reuse act mainly through the first channel, which is why their gains fade.

The remedy requires knowing where the kernel of a LoRA lives. When the up-projection B starts at zero and the down-projection A is frozen or barely moves, the learned update equals the accumulated task gradient multiplied by AᵀA (Proposition 2). A briefly trained LoRA is thus a rank-r random sketch of the task gradient, and the input-side metric of its tangent kernel is AᵀA. With the standard Gaussian initialisation this metric is the seed. It is an unbiased sketch of the full fine-tuning kernel (Malladi et al., 2023) and contains nothing about the task or about earlier tasks. The persistent channel exists inside every adapter, and current practice fills it with noise.

We therefore propose Kernel Inheritance (KIN), which places inherited knowledge in A. After each task, KIN stores a low-rank factor of the task’s full gradient at the shared backbone, a label-conditioned second-moment statistic that is comparable across tasks and free of seeds. For a new task with n labels, the target’s own gradient is unbiased but noisy, and the library is biased but noise-free. KIN scores each stored factor by how much of the target gradient’s energy it captures beyond what the activations alone would give (Proposition 4), forms an inherited subspace from the positively scored factors, and builds A from two parts: the leading directions of the target gradient projected onto the inherited subspace, and the leading directions of its remainder. The split follows the estimated signal energy on each side, so the construction leans on the library when labels are few and returns to a target-only gradient initialisation (Wang et al., 2024; Zhang et al., 2025) when labels are many or the library is unrelated. A is then frozen, B starts at zero, and only B is trained. The starting function is the backbone’s, so any gain is attributable to the kernel channel.

This use of earlier tasks reverses a familiar one. Methods that share weights across tasks compute subspaces of earlier tasks in order to stay away from them and protect old knowledge (Saha et al., 2021; Wang et al., 2023; Liang and Li, 2024; Luo et al., 2026). Under parameter isolation there is nothing to protect, and the same statistics become a prior to reuse.

**Contributions.**

1. **A theory of what can be inherited.** We separate three channels of inheritance and prove that the starting-point channel is transient while the kernel channel persists and is governed by a spectral law. The theory explains why reported reuse gains are early-training gains and predicts when inheritance helps, by how much, and when it hurts.
2. **A structural finding about LoRA.** We show that a short-trained LoRA is a random sketch of the task gradient, derive the chance levels for row-space overlap (r/d) and for cross-seed cosine (r/(r+d+1)), and confirm in a pilot that measured overlaps sit at these levels. Weight-space similarity between such adapters reflects the seed.
3. **A method.** KIN inherits through the kernel by constructing the down-projection from a gradient-moment library with a noise-aware shrinkage rule. It preserves isolation, adds one backward pass and one small matrix per task, and reduces to known target-only initialisations when the library is irrelevant.
4. **A decision rule and an evaluation protocol.** A spectral diagnostic from the same few labels decides between a readout on backbone features, a readout on inherited features, and a new adapter. We evaluate in the few-label regime with label efficiency as the primary measure, where the theory places the effect. **\[Summary of empirical findings to be added.\]**

## 2 Related work

**Continual learning with adapters.** Continual learning methods are usually grouped into regularisation, replay, and parameter isolation (Kirkpatrick et al., 2017; Rusu et al., 2016; Wang et al., 2024b). With large pretrained models, isolation is cheap: Progressive Prompts (Razdaibiedina et al., 2023) keeps one prompt per task, O-LoRA (Wang et al., 2023) and InfLoRA (Liang and Li, 2024) keep one LoRA per task under subspace constraints, and SAPT (Zhao et al., 2024) learns to select and combine task modules. These works concentrate on forgetting and on selection. We take isolation as given and study what the frozen modules can contribute to the learning of a new one.

**Reusing adapters.** SPoT (Vu et al., 2022) transfers soft prompts between tasks, LoraHub (Huang et al., 2024) composes existing LoRAs with few-shot coefficients, and Ostapenko et al. (2024) build and route over a LoRA library. Fisch et al. (2023) learn when to initialise from an earlier checkpoint and measure the benefit as training efficiency. Tabrizian et al. (2026) examine adapter reuse directly and report that the gain arrives early, does not appear in the final test score, and is largely recovered by reusing a random adapter. These papers document the phenomenon. Our Proposition 1 explains it, and our method avoids the channel that causes it.

**Choosing the low-rank factors from gradients.** PiSSA (Meng et al., 2024) initialises LoRA from the principal components of the weight, LoRA-GA (Wang et al., 2024a) from the singular vectors of the first gradient, and LoRA-One (Zhang et al., 2025) proves that the factors of a LoRA align with the singular subspaces of the one-step full gradient, with the randomly initialised factor aligning only after a number of steps. Zhu et al. (2024) show that a frozen random A with a trained B is competitive. All of these use the target task alone. In the few-label regime that concerns us the target gradient is noisy, and we combine it with a library by shrinkage.

**Subspaces of earlier tasks as constraints.** GPM (Saha et al., 2021) stores the activation subspaces of earlier tasks and projects new gradients away from them. O-LoRA, InfLoRA, KeepLoRA (Luo et al., 2026) and SLICE (Pasquali et al., 2026) apply the same principle to low-rank adapters; KeepLoRA freezes an A taken from the first-step gradient after projecting out earlier directions. LoDA (He et al., 2026) fixes A from activation second moments and separates a shared branch from an isolated one, in class-incremental vision models with adapters merged into the backbone. In all of them the earlier subspaces are computed so that the new task can avoid or balance them, because the tasks share weights. Under isolation this motive disappears. We use label-conditioned gradient moments of earlier tasks as a prior for the new task, keep adapters separate, and target sample efficiency.

**Shared subspaces in weight space.** Kaushik et al. (2025; 2026) decompose stacked adapter weights to obtain a shared basis, and SD-LoRA (Wu et al., 2025) reuses earlier low-rank directions with learned magnitudes. Our Proposition 2 and the accompanying pilot indicate that, for short-trained LoRAs with a random A, the row space of the weights is set by the initialisation. A shared weight subspace found among such adapters is then evidence about seeds. KIN defines its shared object in gradient space at a common reference point, where it does not depend on a seed.

**Kernel views of fine-tuning and spectral learning curves.** The neural tangent kernel describes training in the linearised regime (Jacot et al., 2018; Lee et al., 2019), and Malladi et al. (2023) show that it describes few-shot fine-tuning of language models well and that LoRA approximately preserves the fine-tuning kernel. The generalisation error of kernel regression follows a spectral law in which a mode is learned once its eigenvalue passes a threshold that falls with the sample size (Bordelon et al., 2020; Canatar et al., 2021; Simon et al., 2023). Ortiz-Jimenez et al. (2023) use the tangent space to analyse task arithmetic. We use these tools to separate what is inherited through the starting point from what is inherited through the kernel.

**Theory of shared representations.** If tasks share a k-dimensional representation, a new task needs a number of labels proportional to k and not to the ambient dimension, and the shared subspace can be estimated from per-task moment statistics without pooling raw data (Du et al., 2021; Tripuraneni et al., 2020; 2021). This motivates a library of per-task moments in a rehearsal-free setting. The neural feature ansatz (Radhakrishnan et al., 2024) relates the Gram matrix of trained weights to the average gradient outer product, which supports gradient moments over activation moments as the statistic to store.

**Frozen features in continual learning.** RanPAC (McDonnell et al., 2023) shows that frozen pretrained features with a closed-form ridge classifier are a strong continual learner in vision. The first two branches of our decision rule are of this kind, and such readouts are required baselines for any adapter-based method.

## 3 Setting and preliminaries

**Tasks and isolation.** A pretrained model f(x; W₀) receives tasks t = 1, …, T in sequence. Task t provides n\_t labelled examples D\_t = {(x\_i, y\_i)}, and the data of earlier tasks are not available when task t is learned. For each adapted weight matrix W ∈ ℝ^{d\_out × d\_in} of the backbone, task t trains a low-rank update

```latex
W_0 + \Delta W_t, \qquad \Delta W_t = B_t A_t, \qquad A_t \in \mathbb{R}^{r \times d_{\mathrm{in}}},\; B_t \in \mathbb{R}^{d_{\mathrm{out}} \times r},
```

with r much smaller than d\_in. The standard initialisation draws the entries of A\_t from a zero-mean Gaussian and sets B\_t = 0. After training, (A\_t, B\_t) is frozen. At inference a router maps an input to a task index and the corresponding adapter is applied. No trained parameter is modified by later tasks, so accuracy on an earlier task can change only through routing.

**Library.** After task t the learner keeps a library ℒ\_t that may contain the frozen adapters and any statistics computed from D\_1, …, D\_t, but no raw examples. The question of this paper is how ℒ\_{t−1} should enter the learning of task t.

**Inheritance gain and label efficiency.** Let Err\_t(n; ℒ) denote the expected test error on task t of the predictor trained on n labels with access to library ℒ, measured at the end of the training budget. We define the inheritance gain and the label-efficiency ratio as

```latex
\mathcal{G}_t(n) = \mathrm{Err}_t(n; \varnothing) - \mathrm{Err}_t(n; \mathcal{L}_{t-1}), \qquad \mathrm{LE}_t(a) = \frac{n_{\varnothing}(a)}{n_{\mathcal{L}}(a)},
```

where n\_∅(a) and n\_ℒ(a) are the smallest budgets at which the learner without and with the library reaches accuracy a. Measuring at the end of training separates a lasting gain from a faster start.

**Gradients.** Write h\_{i,p} ∈ ℝ^{d\_in} for the input of an adapted matrix at token position p of example i, and δ\_{i,p} ∈ ℝ^{d\_out} for the gradient of the loss with respect to the output of that matrix at the same position. The gradient of the task loss L\_t with respect to the full matrix, evaluated at the backbone, is

```latex
G_t = \nabla_W L_t(W_0) = \frac{1}{n_t} \sum_{i=1}^{n_t} \sum_{p} \delta_{i,p}\, h_{i,p}^{\top} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}.
```

The labels enter G\_t through δ. Its right Gram matrix G\_tᵀG\_t is a label-conditioned second moment over the input space of the matrix, in contrast to the activation second moment Σ\_h = E\[h hᵀ\], which ignores labels. For a subspace S of ℝ^{d\_in} with orthogonal projector P\_S, we call

```latex
\rho_S(G) = \frac{\lVert G P_S \rVert_F^2}{\lVert G \rVert_F^2}
```

the gradient energy captured by S.

**Linearised training.** Let θ collect the trainable parameters with initial value θ₀, let φ(x) = ∇\_θ f(x; θ₀), and let K(x, x′) = ⟨φ(x), φ(x′)⟩ be the tangent kernel. In the linearised regime f(x; θ) = f₀(x) + ⟨φ(x), θ − θ₀⟩ (Jacot et al., 2018; Lee et al., 2019). For the squared loss on training inputs X with labels y, gradient flow for time τ gives

```latex
f_\tau(x) = f_0(x) + K(x, X)\, K^{-1} \left( I - e^{-\tau K / n} \right) \left( y - f_0(X) \right), \qquad K = K(X, X).
```

We use this model to reason about channels of inheritance. Malladi et al. (2023) give evidence that it describes few-shot fine-tuning of pretrained language models when the task is phrased as a prompt, which is the regime we study. We state for each result whether it relies on the linearisation.

## 4 What a frozen adapter can pass on

### 4.1 Three channels

The linearised predictor of Section 3 is determined by three objects: the starting function f₀, the kernel K, and the labels. A library of earlier tasks can therefore affect the predictor for a new task in three ways only.

- **Starting point.** The library changes f₀. Warm-starting the new adapter from an earlier one and initialising from a merged adapter are of this kind.
- **Kernel.** The library changes K, the geometry that decides which functions are cheap to learn from n labels. Choosing the subspace in which the new adapter may move is of this kind.
- **Frozen features.** The library adds a fixed function of the input that training does not alter, such as the hidden states produced under a frozen earlier adapter, on which a readout is fitted. This changes the kernel of the readout and is the strongest form of the second channel. Its cost is that the earlier adapter must be evaluated at inference.

Practical procedures mix the channels. A warm start changes f₀ and, because the adapter weights differ, also perturbs K. The value of the separation is that the channels obey different laws.

### 4.2 The starting point is transient

**Proposition 1 (transience of an inherited starting point).** Consider two linearised learners with the same kernel K and the same training set (X, y) of size n, trained by gradient flow on the squared loss. The first starts from f₀ and the second from f₀ + g. Assume K(X, X) is invertible with eigenpairs (λ\_i, u\_i). Let Δ\_τ be the difference between the two predictors at time τ. Then:

1. On the training set, Δ\_τ(X) = exp(−τK/n) g(X). Along each eigenvector, ⟨u\_i, Δ\_τ(X)⟩ = exp(−τλ\_i/n) ⟨u\_i, g(X)⟩.
2. At a test point x, Δ\_τ(x) = g(x) − K(x, X) K⁻¹ (I − exp(−τK/n)) g(X), which converges to Δ\_∞ = g − Π\_X g, where Π\_X g = K(·, X) K⁻¹ g(X) is the kernel interpolant of g on X.
3. If g belongs to the reproducing kernel Hilbert space ℋ of K, then |Δ\_∞(x)| ≤ P\_X(x) ‖g‖\_ℋ, where P\_X(x)² = K(x, x) − K(x, X) K⁻¹ K(X, x). The factor P\_X(x) is zero on training points and does not increase when training points are added.

The proof is in Appendix A.1. Part 1 says that the data erase an inherited starting point along every direction the kernel can fit, at a rate set by the eigenvalue of that direction. Part 3 says that what survives at test time is the part of the inherited function that the kernel cannot reconstruct from its values on the training inputs, and that this part shrinks as labels accumulate. An inherited starting point is therefore a head start. It is worth the most at step zero and with few labels, and its value decays in both training time and sample size.

This matches what has been observed. Reuse gains concentrate in the first steps and are absent from final scores (Tabrizian et al., 2026), and they are naturally reported as area under the learning curve (Fisch et al., 2023). In our pilot, initialising an SST-2 adapter from a Yelp adapter gives 94.1% against 24.3% exact match at step 8 and 91.3% against 91.2% at step 32 **\[pilot\]**.

**Remark (when a starting point persists).** If g has a component outside ℋ, training cannot remove it and it acts as a fixed offset. That case is the frozen-feature channel under another name: a function supplied by the library that learning leaves untouched.

### 4.3 The kernel persists, and a spectral law governs its value

The converged predictor of a kernel method depends on the kernel at every sample size. For kernel ridge regression this dependence is known in closed form. Let K have eigenvalues λ\_j and eigenfunctions ψ\_j under the input distribution, let the target be y = Σ\_j w\_j ψ\_j plus noise of variance σ², and let δ be the ridge parameter. The expected test error at sample size n is well approximated by

```latex
E_K(n) = \frac{1}{1 - \gamma} \left( \sum_j (1 - \mathcal{L}_j)^2 w_j^2 + \sigma^2 \right), \qquad \mathcal{L}_j = \frac{\lambda_j}{\lambda_j + \kappa}, \qquad \gamma = \frac{1}{n} \sum_j \mathcal{L}_j^2,
```

where the threshold κ is the positive solution of Σ\_j ℒ\_j + δ/κ = n (Bordelon et al., 2020; Canatar et al., 2021; Simon et al., 2023). The quantity ℒ\_j is the learnability of mode j. A mode is learned when its eigenvalue exceeds κ, and κ falls as n grows. The learnabilities sum to at most n, so a kernel has a fixed budget to distribute over modes.

Applying the law to two kernels, the backbone’s K₀ and a kernel K\_s that incorporates an earlier task, gives the kernel-channel gain 𝒢(n) = E\_{K₀}(n) − E\_{K\_s}(n). Three consequences follow.

- **Persistence.** 𝒢(n) is a statement about converged predictors. It does not decay with training time.
- **What matters about the source.** The source enters only through the spectrum of K\_s and the coordinates of the target in its eigenbasis. It helps when it moves target label energy onto modes that are learnable at budget n, that is, modes with eigenvalue above κ(n). Similarity of representations or of weights that is not conditioned on the target labels does not appear in the formula.
- **Decay with n and negative transfer.** As n grows, κ falls and modes that only the inherited kernel could learn become learnable under the backbone kernel too, so 𝒢(n) shrinks. If the source moves target label energy below the threshold, or spends learnability on modes irrelevant to the target, 𝒢(n) is negative.

The law is an approximation that is exact in a high-dimensional limit under a universality assumption, so we treat these consequences as predictions to test. In a pilot on frozen T5-Large decoder states, the predicted and measured readout errors across 255 combinations of target, feature set and budget had correlation 0.985 **\[pilot\]**.

### 4.4 Implication

A lasting gain from earlier tasks has to come through the kernel. Section 5 shows where the kernel of a LoRA lives and what current practice puts there.

## 5 A briefly trained LoRA is a random sketch of the task gradient

The results of this section concern one adapted matrix and do not use the linearisation unless stated.

### 5.1 The sketch identity

Let G\_u = ∇\_W L(W₀ + B\_u A\_u) be the gradient with respect to the full matrix at step u. The chain rule gives ∇\_B L = G\_u A\_uᵀ and ∇\_A L = B\_uᵀ G\_u. The gradient of A is proportional to B, which starts at zero.

**Proposition 2 (sketch identity).** Run gradient descent with step size η from B₀ = 0, and let Ḡ\_τ = Σ\_{u<τ} G\_u be the accumulated full gradient.

1. If A is frozen at A₀, then for every τ

```latex
\Delta W_\tau = B_\tau A_0 = -\eta\, \bar{G}_\tau\, A_0^{\top} A_0 .
```

2. If A is trained with the same step size, let g = max\_u ‖G\_u‖ and a = max\_u ‖A\_u‖ in operator norm. Then ‖A\_τ − A₀‖ ≤ ½ (ηgτ)² a, and the identity of part 1 holds up to a remainder of order a²(ηgτ)³.

The proof is in Appendix A.2. The learned update is the accumulated gradient multiplied on the right by the random positive semidefinite matrix A₀ᵀA₀ of rank r. In the language of randomised linear algebra (Halko et al., 2011), the adapter stores a rank-r random sketch of the task gradient. Part 2 says that under plain gradient descent the drift of A is of second order in the product of step size, gradient scale and number of steps, while the growth of B is of first order. This agrees with the analysis of Zhang et al. (2025), in which the randomly initialised factor aligns with the gradient only after a number of steps that grows with the logarithm of the dimension. With adaptive optimisers the size of the drift is controlled by the step size and the number of steps, so whether A leaves its initial row space within a given budget is an empirical matter.

**Corollary 1 (what weight similarity measures).** Suppose A is frozen at its Gaussian initialisation with independent N(0, σ²) entries.

1. The row space of ΔW is contained in the row space of A₀. Two adapters trained from the same A₀ on any two tasks have the same row space.
2. For two independent initialisations, the row spaces are independent uniformly distributed r-dimensional subspaces, and their expected normalised overlap (1/r) E‖P P′‖²\_F equals r/d\_in.
3. For two independent initialisations and the same accumulated gradient, E⟨ΔW, ΔW′⟩ / E‖ΔW‖²\_F = r/(r + d\_in + 1).
4. For the same initialisation and two accumulated gradients Ḡ₁ and Ḡ₂, E⟨ΔW₁, ΔW₂⟩ / (E‖ΔW₁‖²\_F E‖ΔW₂‖²\_F)^{1/2} equals the cosine between Ḡ₁ and Ḡ₂.

The proof uses the first two moments of a Wishart matrix (Appendix A.3). The corollary gives chance levels against which weight-space similarity should be read. With r = 8 and d\_in = 1024, row-space overlap between seeds should be 0.78% and the cross-seed cosine of two adapters that learned the same gradient should be about 0.008, however similar the tasks are.

**Pilot observation \[pilot; to be re-measured under the final protocol\].** For rank-8 adapters on T5-Large trained with 128 labels per task, the row spaces of the trained down-projections overlap by 97.14% for different tasks with the same seed, 1.01% for the same task with different seeds, and 0.83% for different tasks with different seeds, against a chance level of 0.78%. The cosine between updates is 0.064, 0.052 and 0.005 for the same three pairings. The first set of numbers is what parts 1 and 2 predict. The cross-seed cosine exceeds the level of part 3, which indicates a small task-dependent movement of A, and the same-seed cosine is by part 4 an estimate of the cosine between the gradients of different tasks. The column spaces of B overlap by 12.5% across seeds of the same task. Since the column space of B is contained in that of Ḡ, an overlap this far below one suggests that the task gradient spreads over many more than r directions, of which each seed keeps a random few.

### 5.2 The kernel of a LoRA

With A frozen, the adapted model is linear in B at first order, and for a scalar output the tangent features are ∂f/∂B = Σ\_p δ\_p(x) (A h\_p(x))ᵀ. The tangent kernel of the adapter is therefore

```latex
K_B(x, x') = \sum_{p, p'} \big\langle \delta_p(x), \delta_{p'}(x') \big\rangle \; h_p(x)^{\top} A^{\top} A \, h_{p'}(x') .
```

The kernel of full fine-tuning of the same matrix, K\_W, is the same expression with AᵀA replaced by the identity. Three facts follow.

- The matrix M = AᵀA is the input-side metric of the adapter’s kernel. Choosing A is choosing the kernel.
- With the Gaussian initialisation, E\[M\] = rσ² I, so E\[K\_B\] is proportional to K\_W. A random-A LoRA is an unbiased rank-r sketch of the full fine-tuning kernel, consistent with the observation of Malladi et al. (2023) that LoRA approximately preserves that kernel. It contains no information about the task at hand or about earlier tasks.
- By Proposition 1 an inherited B affects the predictor through the transient channel. By Section 4.3 an inherited M affects it through the persistent one.

**Proposition 3 (energy captured by a frozen sketch).** Let A have orthonormal rows spanning a subspace S, and let G be the gradient at the backbone. One gradient step on B with step size η changes the loss by −η ‖G P\_S‖²\_F + O(η²). Over all r-dimensional subspaces, ‖G P\_S‖²\_F is maximised by the span of the top r right singular vectors of G, where it equals the sum of the r largest squared singular values. For a uniformly random S its expectation is (r/d\_in) ‖G‖²\_F.

This fact underlies gradient-based initialisations (Wang et al., 2024a; Zhang et al., 2025; Luo et al., 2026) and we restate it to fix notation (Appendix A.4). In the terms of Section 3, a random sketch captures gradient energy ρ\_S = r/d\_in on average, and the best sketch captures the top-r share of the spectrum.

### 5.3 Few labels: the best sketch has to be estimated

The optimal subspace of Proposition 3 belongs to the population gradient G\*. With n labels we observe Ĝ = G\* + E, where E is sampling noise whose size grows as n falls. Target-only initialisations take the top singular vectors of Ĝ and therefore fit noise exactly when labels are scarce, which is when inheritance matters most. A library of earlier tasks offers subspaces that are fixed in advance. They are biased, since they come from other tasks, but they carry no sampling noise from the target. The next result shows how to tell from noisy data whether such a subspace is useful.

**Proposition 4 (chance-corrected alignment).** Let Ĝ = G\* + E with E\[E\] = 0 and E\[EᵀE\] = ε² Σ̄, where Σ̄ is positive semidefinite with unit trace. Let S be a subspace chosen independently of the target sample, with projector P\_S, and let c\_S = tr(P\_S Σ̄). Then

```latex
\mathbb{E}\,\lVert \hat{G} P_S \rVert_F^2 = \lVert G^{*} P_S \rVert_F^2 + \varepsilon^2 c_S, \qquad \mathbb{E}\Big[ \lVert \hat{G} P_S \rVert_F^2 - c_S \lVert \hat{G} \rVert_F^2 \Big] = \big( \rho_S(G^{*}) - c_S \big)\, \lVert G^{*} \rVert_F^2 .
```

The expected chance-corrected score has the sign of ρ\_S(G\*) − c\_S at every noise level. Inside S the ratio of signal energy to noise energy is ρ\_S / c\_S times the ratio in the whole space.

The proof is one line (Appendix A.5). The constant c\_S is the share of the noise that falls in S. For isotropic noise it equals dim(S)/d\_in. Per-example gradients are sums of outer products δhᵀ, so their noise lives where the activations live, and a natural plug-in is Σ̄ = Σ\_h / tr(Σ\_h), which makes c\_S the share of activation energy in S. This quantity needs no labels. The proposition then reads: a stored subspace is worth inheriting when it captures more of the target’s label-conditioned gradient energy than of its label-free activation energy, and projecting the noisy gradient onto such a subspace improves its signal-to-noise ratio by the factor ρ\_S / c\_S. This is the parameter-level counterpart of the statement in Section 4.3 that only label-conditioned similarity matters.

## 6 Method: Kernel Inheritance

KIN turns the analysis into a procedure with two parts. The first is an adapter whose down-projection is inherited (Sections 6.1 to 6.4). The second is a decision rule that uses inherited features when they suffice and trains an adapter only when needed (Section 6.5). Algorithm 1 summarises both.

### 6.1 What is stored after each task

When task s is finished, KIN makes one additional pass over D\_s to compute the full gradient G\_s of every adapted matrix at the backbone W₀, using the task loss restricted to the valid label set so that output-format effects do not dominate. It stores a rank-q truncated right factor

```latex
G_s \approx U_s \Lambda_s V_s^{\top}, \qquad \text{keep } V_s \in \mathbb{R}^{d_{\mathrm{in}} \times q} \text{ and } \Lambda_s = \mathrm{diag}(\lambda_{s,1}, \dots, \lambda_{s,q}) .
```

Three properties motivate this choice. The gradient is label-conditioned, which Section 4.3 and Proposition 4 identify as the relevant kind of similarity. It is taken at the same point W₀ for every task, so the stored subspaces are comparable across tasks and do not depend on any adapter’s seed. And by Proposition 3 and the alignment result of Zhang et al. (2025), its leading right singular vectors are the directions in which an update for that task is most effective. The memory cost per adapted matrix is q(d\_in + 1) numbers, the size of the A factor of a rank-q LoRA. No raw data are kept.

### 6.2 Scoring the library against a new task

For a new task t with n labels, KIN computes the noisy gradient Ĝ\_t at W₀ and the activation second moment Σ̂\_h from the same n inputs. Following Proposition 4, each stored factor receives the chance-corrected score

```latex
a_s = \frac{\lVert \hat{G}_t V_s \rVert_F^2}{\lVert \hat{G}_t \rVert_F^2} - \frac{\mathrm{tr}\big( V_s^{\top} \hat{\Sigma}_h V_s \big)}{\mathrm{tr}\, \hat{\Sigma}_h} ,
```

summed over adapted matrices with numerators and denominators pooled. The first term is the share of the target’s gradient energy in the stored subspace. The second is the share of its activation energy there, the level expected from noise. To set a threshold without tuning, KIN recomputes the score with the target labels permuted, which keeps the activations and destroys the label conditioning, and retains the sources whose score exceeds the upper quantile of this null. Call the retained set 𝒮\_t. If it is empty, the method proceeds without a library.

### 6.3 The inherited subspace

The retained factors are merged into a weighted Gram matrix and truncated:

```latex
C_t = \sum_{s \in \mathcal{S}_t} \pi_s\, V_s \tilde{\Lambda}_s^{2} V_s^{\top}, \qquad \pi_s \propto a_s, \qquad S_t = \text{span of the top } m \text{ eigenvectors of } C_t ,
```

where Λ̃\_s is Λ\_s normalised to unit Frobenius norm and m is a small multiple of r. Merging in this way is the moment-based estimate of a shared subspace from per-task statistics (Tripuraneni et al., 2021), computed without access to earlier data. Directions supported by several related tasks accumulate weight.

### 6.4 A shrinkage sketch for the down-projection

Let P be the projector onto S\_t. KIN splits the target gradient into the part inside the inherited subspace, Ĝ\_t P, and the remainder, Ĝ\_t (I − P). It estimates the noise in each part by splitting the n examples into two halves with gradients Ĝ⁽¹⁾ and Ĝ⁽²⁾. Since each half carries twice the noise variance of the full sample and the halves are independent,

```latex
\hat{\varepsilon}^2_{\mathrm{in}} = \tfrac{1}{4} \big\lVert (\hat{G}^{(1)} - \hat{G}^{(2)}) P \big\rVert_F^2, \qquad \hat{\varepsilon}^2_{\mathrm{out}} = \tfrac{1}{4} \big\lVert (\hat{G}^{(1)} - \hat{G}^{(2)}) (I - P) \big\rVert_F^2
```

are unbiased estimates of the noise energy of Ĝ\_t on each side. The denoised signal energies and the rank split are

```latex
e_{\mathrm{in}} = \big( \lVert \hat{G}_t P \rVert_F^2 - \hat{\varepsilon}^2_{\mathrm{in}} \big)_{+}, \quad e_{\mathrm{out}} = \big( \lVert \hat{G}_t (I - P) \rVert_F^2 - \hat{\varepsilon}^2_{\mathrm{out}} \big)_{+}, \quad r_1 = \min\!\Big( \Big\lfloor r\, \frac{e_{\mathrm{in}}}{e_{\mathrm{in}} + e_{\mathrm{out}}} \Big\rceil,\; r - r_{\min} \Big), \quad r_2 = r - r_1 .
```

The rows of A are the top r₁ right singular vectors of Ĝ\_t P followed by the top r₂ right singular vectors of Ĝ\_t (I − P). The two groups lie in orthogonal subspaces, so A has orthonormal rows. It is rescaled by a constant so that tr(A Σ̂\_h Aᵀ) matches its expected value under the standard initialisation, which keeps the effective learning rate of B unchanged. Then A is frozen, B is set to zero, and only B is trained.

The construction behaves as a shrinkage estimator of the optimal sketch of Proposition 3.

- **Few labels.** Outside S\_t the gradient is mostly noise, e\_out is small, and almost all rank goes to the inherited part, where projection has raised the signal-to-noise ratio by the factor ρ/c of Proposition 4.
- **Many labels.** The noise estimates vanish, and the rank is divided according to where the target’s gradient energy lies.
- **Unrelated library.** The retained set is empty or e\_in is near zero, r₁ = 0, and A reduces to the leading right singular vectors of the target gradient, a frozen-A form of gradient-based initialisation (Wang et al., 2024a; Zhang et al., 2025; Luo et al., 2026).
- **Safety.** At least r\_min rows always come from the remainder, so directions the library lacks are never excluded.

Because B starts at zero, the starting function is the backbone’s. Any difference from a random-A or target-only adapter at the end of training is therefore a kernel-channel effect. Because A is built from quantities defined at W₀, two runs of the same task with different seeds share the same A up to sampling of the n labels, and their updates become comparable in weight space, which Corollary 1 shows is not the case for standard LoRA.

### 6.5 Deciding whether to train an adapter

The frozen-feature channel of Section 4.1 is available at no training cost. Let φ₀(x) be pooled hidden states of the backbone and φ\_s(x) the same states computed with the frozen adapter of a retained source s. KIN fits ridge readouts on φ₀ and on (φ₀, φ\_s) for the best-scored sources and computes their leave-one-out errors in closed form from the n labels. By Section 4.3 these errors are governed by how much target label energy lies on modes learnable at budget n, so they serve as a spectral diagnostic with three outcomes.

1. The backbone readout is already accurate: the task is served by a readout on φ₀ and no adapter is trained.
2. A source readout is accurate: the task is served by a readout on inherited features, at the inference cost of evaluating that source adapter.
3. Neither is accurate: the target label energy lies outside what existing features make learnable, and a KIN adapter is trained as in Sections 6.2 to 6.4.

When an adapter is trained, the final predictor is chosen among the three candidates on held-out labels. The readouts are also the baselines an adapter must beat to justify its cost.

### 6.6 Routing

KIN leaves routing unchanged and makes no claim about it. We use a nearest-centroid router with a shared covariance on frozen backbone embeddings of the input, and we report results both with the task identity given and with the router, so that the effect of inheritance is not confounded with routing accuracy.

### 6.7 Algorithm and cost

```
Algorithm 1  Kernel Inheritance for task t
Input: backbone W0, data D_t (n labels), library L = {(V_s, Lambda_s, adapter_s)}, rank r, r_min, m
 1  compute G_hat, half-sample gradients G1, G2, and Sigma_h at W0          # one backward pass
 2  for each s in L: score a_s (Sec. 6.2); keep S_t = {s : a_s above permutation null}
 3  fit ridge readouts on phi_0 and on (phi_0, phi_s) for top-scored s; get LOO errors
 4  if a readout is accurate enough: store it as the predictor for task t; go to 9
 5  C_t = sum_s pi_s V_s Lambda_s^2 V_s^T;  P = projector on top-m eigenspace of C_t
 6  estimate noise and signal energies inside and outside P; set r1, r2 (Sec. 6.4)
 7  A = [top-r1 right singular vectors of G_hat P ; top-r2 of G_hat (I - P)], rescaled; freeze A
 8  B = 0; train B on D_t; select among adapter and readouts on held-out labels
 9  compute G_t on D_t at W0; store (V_t, Lambda_t) and the frozen predictor in L
```

Compared with a standard LoRA, KIN adds one forward and backward pass over D\_t at the backbone, a few passes with permuted labels for the null, and truncated singular value decompositions of d\_out × d\_in matrices. It trains half as many adapter parameters, since A is frozen. Storage grows by one d\_in × q matrix per adapted matrix and task.

### 6.8 Predictions

The theory makes five predictions that the experiments are designed to test.

- **P1 (persistence).** With the same training budget, the advantage of an inherited A over a random A is present at the end of training for small n when a related task is in the library. The advantage of a warm start is confined to early steps.
- **P2 (decay in n).** The advantage of KIN over a target-only gradient sketch shrinks as n grows and disappears once the target gradient is clean.
- **P3 (bounded cost).** With an unrelated library, KIN is within noise of the target-only sketch.
- **P4 (identifiability).** The cross-seed cosine between updates for the same task rises from the chance level of Corollary 1 to a value far above it.
- **P5 (captured energy).** Across tasks, the denoised gradient energy captured by A predicts the accuracy gain over a random A.

## 7 Experiments

**\[This section is intentionally left blank. Only the headings are fixed.\]**

### 7.1 Setup

&#91;Benchmarks and task order, backbones, label budgets, adapter configuration, baselines, metrics, seeds.\]

### 7.2 Main results: label efficiency and final accuracy

&#91;Table and learning curves.\]

### 7.3 Tests of the theory

&#91;P1 persistence, P2 decay in n, P3 bounded cost, P4 identifiability, P5 captured energy. Spectral-law prediction against measured error. Weight-space overlap against the chance levels of Corollary 1.\]

### 7.4 Ablations

&#91;Gradient moments against activation moments. Shrinkage against library-only and target-only. Rank split. Library size and composition. Source-label intervention.\]

### 7.5 Decision rule, routing and cost

&#91;Share of tasks served by readouts. Results with given and with routed task identity. Compute and storage.\]

## 8 Discussion and limitations

**Inheritance is a few-label phenomenon.** The spectral law implies that the gain from any inherited kernel shrinks as labels accumulate. A benchmark that gives every task enough labels to learn its modes from the backbone alone will show little forward transfer whatever the method. This is a property of the problem. It argues for reporting label efficiency across budgets, and for separating tasks whose features the backbone already exposes from tasks that require new ones.

**When there is nothing to inherit.** If a backbone was pretrained with supervision on tasks close to the benchmark, an adapter mostly learns to expose existing features at the readout position, and a linear readout on frozen states can match it. Our decision rule handles this case by not training an adapter, and the experiments must include backbones and tasks without such exposure for the adapter branch to be informative.

**Scope of the theory.** Proposition 1 and the spectral law hold for linearised training with squared loss. We use them to separate channels and to generate predictions, and we test the predictions on the actual models. Proposition 2 is exact for a frozen A under gradient descent and approximate otherwise. Under adaptive optimisers the drift of A depends on the step size and the number of steps, and long training budgets may leave the sketch regime. Proposition 4 assumes that the inherited subspace is independent of the target sample and models the noise by its second moment only.

**The gradient at the backbone.** KIN stores and compares gradients at W₀. This gives a common reference point, but directions that become important only after the model has moved are not represented. Accumulating gradients along the source’s training trajectory, or storing a second factor at the end of training, are natural extensions.

**Where and what.** An inherited A tells the new adapter where to learn. A frozen source adapter with a readout transfers what was learned. When a closely related source exists, the second is the stronger prior, which is why the decision rule tries it first. The adapter branch is aimed at tasks that are partly related to the library and still need new features.

**Relation to the neural feature ansatz.** The ansatz states that the Gram matrix of trained weights aligns with the average gradient outer product (Radhakrishnan et al., 2024). For a LoRA with a random frozen A the Gram matrix of the update is confined to the row space of A and cannot satisfy this relation. KIN can be read as restoring it at initialisation with an estimate that pools the target with earlier tasks. The ansatz has been proved for linear networks, so we offer this as an interpretation.

**Beyond classification.** The construction applies to any loss with a gradient. For generation tasks the label-restricted loss of Section 6.1 has no direct analogue, and the readout branch of the decision rule does not apply as stated.

**Broader considerations.** KIN stores gradient factors and keeps no raw examples. Gradients can leak information about training data, and deployments with privacy constraints should treat the stored factors accordingly.

## 9 Conclusion

We asked what a frozen LoRA can pass on to a later task when adapters are kept in isolation. A linearised analysis separates three channels and shows that an inherited starting point is transient while an inherited kernel persists, which accounts for the repeated finding that adapter reuse speeds up training without improving its outcome. We showed that a short-trained LoRA is a random sketch of the task gradient, so that its weights carry the seed in the factor that defines its kernel. Kernel Inheritance fills that factor with a noise-aware combination of the new task’s gradient and a library of gradient moments from earlier tasks, and it trains an adapter only when a spectral diagnostic says that existing features are insufficient. **\[One sentence on the empirical outcome to be added.\]** More broadly, the results suggest that the useful object to keep from a finished task is a description of where learning happened, expressed in coordinates that do not depend on how the adapter was initialised.

## References

**\[Author lists and venues were written partly from memory and must be checked against the originals before submission.\]**

- Bordelon, B., Canatar, A., and Pehlevan, C. (2020). Spectrum dependent learning curves in kernel regression and wide neural networks. ICML.
- Canatar, A., Bordelon, B., and Pehlevan, C. (2021). Spectral bias and task-model alignment explain generalization in kernel regression and infinitely wide neural networks. Nature Communications, 12.
- Du, S. S., Hu, W., Kakade, S. M., Lee, J. D., and Lei, Q. (2021). Few-shot learning via learning the representation, provably. ICLR.
- Fisch, A., Rannen-Triki, A., Pascanu, R., Bornschein, J., Lazaridou, A., Gribovskaya, E., and Ranzato, M. (2023). Towards robust and efficient continual language learning. arXiv:2307.05741.
- Halko, N., Martinsson, P.-G., and Tropp, J. A. (2011). Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions. SIAM Review, 53(2).
- He, L., Cheng, D., Wang, H., Yang, X., Wang, N., and Gao, X. (2026). Task-driven subspace decomposition for knowledge sharing and isolation in LoRA-based continual learning. ICML.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. (2022). LoRA: low-rank adaptation of large language models. ICLR.
- Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., and Lin, M. (2024). LoraHub: efficient cross-task generalization via dynamic LoRA composition. COLM.
- Jacot, A., Gabriel, F., and Hongler, C. (2018). Neural tangent kernel: convergence and generalization in neural networks. NeurIPS.
- Kaushik, P., Chaudhari, S., Vaidya, A., Chellappa, R., and Yuille, A. (2025). The universal weight subspace hypothesis. arXiv:2512.05117.
- Kaushik, P., Vaidya, A., Chaudhari, S., Chellappa, R., and Yuille, A. (2026). Shared LoRA subspaces for almost strict continual learning. arXiv:2602.06043.
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS, 114(13).
- Lee, J., Xiao, L., Schoenholz, S. S., Bahri, Y., Novak, R., Sohl-Dickstein, J., and Pennington, J. (2019). Wide neural networks of any depth evolve as linear models under gradient descent. NeurIPS.
- Liang, Y.-S. and Li, W.-J. (2024). InfLoRA: interference-free low-rank adaptation for continual learning. CVPR.
- Luo, M.-L., Zhou, Z.-H., Zhang, Y.-L., Wan, Y., Zhang, M.-L., and Wei, T. (2026). KeepLoRA: continual learning with residual gradient adaptation. arXiv:2601.19659.
- Malladi, S., Wettig, A., Yu, D., Chen, D., and Arora, S. (2023). A kernel-based view of language model fine-tuning. ICML.
- McDonnell, M. D., Gong, D., Parvaneh, A., Abbasnejad, E., and van den Hengel, A. (2023). RanPAC: random projections and pre-trained models for continual learning. NeurIPS.
- Meng, F., Wang, Z., and Zhang, M. (2024). PiSSA: principal singular values and singular vectors adaptation of large language models. NeurIPS.
- Ortiz-Jimenez, G., Favero, A., and Frossard, P. (2023). Task arithmetic in the tangent space: improved editing of pre-trained models. NeurIPS.
- Ostapenko, O., Su, Z., Ponti, E. M., Charlin, L., Le Roux, N., Pereira, M., Caccia, L., and Sordoni, A. (2024). Towards modular LLMs by building and reusing a library of LoRAs. ICML.
- Pasquali, J., et al. (2026). Low-rank adapters initialization via gradient surgery for continual learning. arXiv:2605.12752.
- Radhakrishnan, A., Beaglehole, D., Pandit, P., and Belkin, M. (2024). Mechanism for feature learning in neural networks and backpropagation-free machine learning models. Science, 383.
- Razdaibiedina, A., Mao, Y., Hou, R., Khabsa, M., Lewis, M., and Almahairi, A. (2023). Progressive prompts: continual learning for language models. ICLR.
- Rusu, A. A., et al. (2016). Progressive neural networks. arXiv:1606.04671.
- Saha, G., Garg, I., and Roy, K. (2021). Gradient projection memory for continual learning. ICLR.
- Simon, J. B., Dickens, M., Karkada, D., and DeWeese, M. R. (2023). The eigenlearning framework: a conservation law perspective on kernel regression and wide neural networks. TMLR.
- Tabrizian, Mesabah, and Vollmer (2026). What adapter reuse buys. arXiv:2612.27687. \[Read through a third-party summary only. Verify every claim attributed to it.\]
- Tripuraneni, N., Jordan, M. I., and Jin, C. (2020). On the theory of transfer learning: the importance of task diversity. NeurIPS.
- Tripuraneni, N., Jin, C., and Jordan, M. I. (2021). Provable meta-learning of linear representations. ICML.
- Vu, T., Lester, B., Constant, N., Al-Rfou, R., and Cer, D. (2022). SPoT: better frozen model adaptation through soft prompt transfer. ACL.
- Wang, L., Zhang, X., Su, H., and Zhu, J. (2024b). A comprehensive survey of continual learning: theory, method and application. IEEE TPAMI.
- Wang, S., Yu, L., and Li, J. (2024a). LoRA-GA: low-rank adaptation with gradient approximation. NeurIPS.
- Wang, X., Chen, T., Ge, Q., Xia, H., Bao, R., Zheng, R., Zhang, Q., Gui, T., and Huang, X. (2023). Orthogonal subspace learning for language model continual learning. Findings of EMNLP.
- Wendland, H. (2005). Scattered Data Approximation. Cambridge University Press.
- Wu, Y., et al. (2025). SD-LoRA: scalable decoupled low-rank adaptation for class incremental learning. ICLR.
- Zhang, Y., Liu, F., and Chen, Y. (2025). LoRA-One: one-step full gradient could suffice for fine-tuning large language models, provably and efficiently. ICML.
- Zhao, W., et al. (2024). SAPT: a shared attention framework for parameter-efficient continual learning of large language models. ACL.
- Zhu, J., Greenewald, K., Nadjahi, K., et al. (2024). Asymmetry in low-rank adapters of foundation models. ICML.

## Appendix A: Proofs

### A.1 Proof of Proposition 1

In the linearised model f\_τ(x) = f₀(x) + ⟨φ(x), θ\_τ − θ₀⟩. Let Φ be the matrix with rows φ(x\_i)ᵀ, so that K = ΦΦᵀ. Gradient flow on the loss (1/2n) Σ\_i (f(x\_i) − y\_i)² gives

```latex
\frac{d\theta_\tau}{d\tau} = -\frac{1}{n} \Phi^{\top} \big( f_\tau(X) - y \big), \qquad \frac{d}{d\tau} \big( f_\tau(X) - y \big) = -\frac{1}{n} K \big( f_\tau(X) - y \big),
```

hence f\_τ(X) − y = exp(−τK/n)(f₀(X) − y). Integrating the first equation gives θ\_τ − θ₀ = ΦᵀK⁻¹(I − exp(−τK/n))(y − f₀(X)), which yields the test-point formula of Section 3.

*Part 1.* The two learners share Φ. Subtracting their training residuals gives Δ\_τ(X) = exp(−τK/n) g(X). Expanding in the eigenvectors of K gives the modewise statement.

*Part 2.* The test-point formula is affine in the starting function. Replacing f₀ by f₀ + g and subtracting gives Δ\_τ(x) = g(x) − K(x, X)K⁻¹(I − exp(−τK/n)) g(X). Since K is positive definite the exponential vanishes as τ grows, which gives Δ\_∞ = g − Π\_X g.

*Part 3.* For g in ℋ, the reproducing property writes g(x) − Π\_X g(x) as the ℋ inner product of g with the function k\_x = K(·, x) − K(·, X)K⁻¹K(X, x). By the Cauchy–Schwarz inequality, |Δ\_∞(x)| is at most the ℋ-norm of g times the ℋ-norm of k\_x, and the squared ℋ-norm of k\_x is K(x, x) − K(x, X)K⁻¹K(X, x) = P\_X(x)². The ℋ-norm of k\_x is the distance in ℋ from K(·, x) to the span of the functions K(·, x\_i). It is zero when x is a training point, and enlarging the span cannot increase a distance (Wendland, 2005). ∎

### A.2 Proof of Proposition 2

*Part 1.* With A fixed at A₀ the update of B is B\_{u+1} = B\_u − ηG\_uA₀ᵀ. From B₀ = 0, induction gives B\_τ = −η Σ\_{u<τ} G\_u A₀ᵀ = −η Ḡ\_τ A₀ᵀ, and multiplying by A₀ gives the identity.

*Part 2.* The updates are B\_{u+1} = B\_u − ηG\_uA\_uᵀ and A\_{u+1} = A\_u − ηB\_uᵀG\_u. From the first, ‖B\_u‖ ≤ η u g a. From the second,

```latex
\lVert A_\tau - A_0 \rVert \le \eta \sum_{u < \tau} \lVert B_u \rVert\, g \le \eta^2 g^2 a \sum_{u < \tau} u \le \tfrac{1}{2} (\eta g \tau)^2 a .
```

Writing B\_τ = −ηḠ\_τA₀ᵀ − η Σ\_u G\_u(A\_u − A₀)ᵀ, the second term has norm at most ½ a(ηgτ)³. Multiplying B\_τ by A\_τ = A₀ + (A\_τ − A₀) and collecting terms gives ΔW\_τ = −ηḠ\_τA₀ᵀA₀ + R with ‖R‖ of order a²(ηgτ)³, while the leading term is of order a²ηgτ. ∎

### A.3 Proof of Corollary 1

*Part 1* is immediate from ΔW = B A₀.

*Part 2.* The projector onto the row space of a Gaussian matrix, P = A₀ᵀ(A₀A₀ᵀ)⁻¹A₀, is invariant in distribution under rotations of ℝ^{d\_in}, so E\[P\] = (r/d\_in) I. For independent P and P′, E‖PP′‖²\_F = E tr(PP′) = tr(E\[P\]E\[P′\]) = r²/d\_in. Dividing by r gives r/d\_in.

*Parts 3 and 4.* Let M = A₀ᵀA₀. It is a Wishart matrix with r degrees of freedom and scale σ²I, so E\[M\] = rσ²I and E\[M²\] = σ⁴ r(r + d\_in + 1) I. With ΔW = −ηḠM and an independent copy M′,

```latex
\mathbb{E} \langle \bar{G} M, \bar{G} M' \rangle = \mathrm{tr}\big( \mathbb{E}[M]\, \bar{G}^{\top} \bar{G}\, \mathbb{E}[M'] \big) = r^2 \sigma^4 \lVert \bar{G} \rVert_F^2, \qquad \mathbb{E} \lVert \bar{G} M \rVert_F^2 = \mathrm{tr}\big( \bar{G}^{\top} \bar{G}\, \mathbb{E}[M^2] \big) = \sigma^4 r (r + d_{\mathrm{in}} + 1) \lVert \bar{G} \rVert_F^2 .
```

The ratio is r/(r + d\_in + 1). For part 4, with a common M, E⟨Ḡ₁M, Ḡ₂M⟩ = tr(Ḡ₁ᵀḠ₂ E\[M²\]) = σ⁴ r(r + d\_in + 1)⟨Ḡ₁, Ḡ₂⟩, and dividing by the geometric mean of the two expected squared norms leaves the cosine between Ḡ₁ and Ḡ₂. ∎

### A.4 Proof of Proposition 3

A first-order expansion gives L(W₀ + ΔW) = L(W₀) + ⟨G, ΔW⟩ + O(‖ΔW‖²). After one step on B from zero, ΔW = −ηGAᵀA, so ⟨G, ΔW⟩ = −η‖GAᵀ‖²\_F = −η tr(P\_S GᵀG) = −η‖GP\_S‖²\_F. By Ky Fan’s maximum principle, tr(P GᵀG) over rank-r orthogonal projectors is maximised by the projector onto the top r eigenvectors of GᵀG, which are the top r right singular vectors of G, with value equal to the sum of the r largest squared singular values. For a uniformly random subspace E\[P\_S\] = (r/d\_in)I, which gives the last claim. ∎

### A.5 Proof of Proposition 4

Since P\_S is independent of E and E has mean zero,

```latex
\mathbb{E} \lVert (G^{*} + E) P_S \rVert_F^2 = \lVert G^{*} P_S \rVert_F^2 + \mathbb{E}\, \mathrm{tr}\big( P_S E^{\top} E P_S \big) = \lVert G^{*} P_S \rVert_F^2 + \varepsilon^2\, \mathrm{tr}( P_S \bar{\Sigma} ) .
```

Taking P\_S = I gives E‖Ĝ‖²\_F = ‖G\*‖²\_F + ε². Subtracting c\_S times the second identity from the first cancels the noise terms and leaves (ρ\_S(G\*) − c\_S)‖G\*‖²\_F. The signal-to-noise ratio inside S is ‖G\*P\_S‖²\_F / (ε²c\_S), which equals ρ\_S/c\_S times the ratio ‖G\*‖²\_F / ε² in the whole space. ∎

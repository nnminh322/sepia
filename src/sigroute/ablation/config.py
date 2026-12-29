"""Single source of truth for the T5-Large SuperNI ablation suite.

The suite is deliberately crossed: expert-side variants train a new LoRA bank but
reuse the full router, while router-side variants reuse an existing expert bank.
That keeps each row surgical and avoids spending GPU time on an unchanged module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


# Shared provenance tag for held-out cross-expert losses.  Keeping this in the
# dependency-light config module lets both the cache writer and router reader
# enforce exactly the same protocol without importing the model stack.
REGRET_CACHE_PROTOCOL = "t5_conditional_regret_cache_v1"


SUPERNI_ORDERS: dict[str, tuple[str, ...]] = {
    "superni_order1": (
        "task1572_samsum_summary",
        "task363_sst2_polarity_classification",
        "task1290_xsum_summarization",
        "task181_outcome_extraction",
        "task002_quoref_answer_generation",
        "task1510_evalution_relation_extraction",
        "task639_multi_woz_user_utterance_generation",
        "task1729_personachat_generate_next",
        "task073_commonsenseqa_answer_generation",
        "task1590_diplomacy_text_generation",
        "task748_glucose_reverse_cause_event_detection",
        "task511_reddit_tifu_long_text_summarization",
        "task591_sciq_answer_generation",
        "task1687_sentiment140_classification",
        "task875_emotion_classification",
    ),
    "superni_order2": (
        "task748_glucose_reverse_cause_event_detection",
        "task073_commonsenseqa_answer_generation",
        "task1590_diplomacy_text_generation",
        "task639_multi_woz_user_utterance_generation",
        "task1572_samsum_summary",
        "task1687_sentiment140_classification",
        "task591_sciq_answer_generation",
        "task363_sst2_polarity_classification",
        "task1510_evalution_relation_extraction",
        "task1729_personachat_generate_next",
        "task181_outcome_extraction",
        "task511_reddit_tifu_long_text_summarization",
        "task002_quoref_answer_generation",
        "task1290_xsum_summarization",
        "task875_emotion_classification",
    ),
}

LONG_ORDERS: dict[str, tuple[str, ...]] = {
    "long_order3": (
        "yelp", "amazon", "mnli", "cb", "copa", "qqp", "rte", "imdb",
        "sst2", "dbpedia", "agnews", "yahoo", "multirc", "boolq", "wic",
    ),
    "long_order4": (
        "mnli", "cb", "wic", "copa", "qqp", "boolq", "rte", "imdb",
        "yelp", "amazon", "sst2", "dbpedia", "agnews", "multirc", "yahoo",
    ),
}

# Combined lookup for order → task tuple. SUPERNI_ORDERS is kept as-is for
# back-compat with the SuperNI orchestrator; new callers should use ORDERS.
ORDERS: dict[str, tuple[str, ...]] = {**SUPERNI_ORDERS, **LONG_ORDERS}

ORDER_ALIASES = {
    "sni1": "superni_order1",
    "order1": "superni_order1",
    "o1": "superni_order1",
    "sni2": "superni_order2",
    "order2": "superni_order2",
    "o2": "superni_order2",
    "lo3": "long_order3",
    "order3": "long_order3",
    "o3": "long_order3",
    "lo4": "long_order4",
    "order4": "long_order4",
    "o4": "long_order4",
}


def normalize_order(value: str) -> str:
    key = str(value).strip().lower().replace("-", "_")
    key = ORDER_ALIASES.get(key, key)
    if key not in ORDERS:
        valid = ", ".join(sorted(ORDERS))
        raise ValueError(f"Unsupported T5 ablation order {value!r}; expected {valid} or both")
    return key


# Fully resolved official DR-off configuration. Explicit values prevent an inherited
# shell environment from silently changing an ablation. The ordinary T5 runner is
# untouched unless the ablation orchestrator passes these variables.
FULL_EXPERT_ENV: dict[str, str] = {
    "TBDPEN_T5_K": "5",
    "TBDPEN_T5_TOPOLOGY_K": "8",
    "TBDPEN_T5_TIL_DEGRADATION": "0",
    "TBDPEN_T5_SHRINKAGE": "ss_diag",
    "TBDPEN_T5_SCORE": "student_t",
    "TBDPEN_T5_ROUTER_MODE": "copula",
    "TBDPEN_T5_COPULA_RANK": "8",
    "TBDPEN_T5_GEO_LOSS": "1",
    "TBDPEN_T5_RARITY_GAMMA": "0.6",
    "TBDPEN_T5_RARITY_MIN": "0.5",
    "TBDPEN_T5_RARITY_MAX": "3.0",
    "TBDPEN_T5_BOUNDARY_LAMBDA": "1.0",
    "TBDPEN_T5_WEIGHT_MIN": "0.5",
    "TBDPEN_T5_WEIGHT_MAX": "3.0",
    "TBDPEN_T5_WEIGHT_STRENGTH": "0.5",
    "TBDPEN_T5_NORMALIZE_WEIGHTS": "1",
    "TBDPEN_T5_LABEL_SMOOTHING": "0.05",
    "TBDPEN_T5_COMPONENT_ENTROPY": "1",
    "TBDPEN_T5_LORA_PLUS": "1",
    "TBDPEN_T5_LORA_PLUS_RATIO": "8.0",
    "TBDPEN_T5_ENERGY_HIDDEN": "128",
    "TBDPEN_T5_RESIDUAL_LR": "0.001",
    "TBDPEN_T5_RESIDUAL_EPOCHS": "5",
    "TBDPEN_T5_ETA_BOUNDARY": "0.5",
    "TBDPEN_T5_N_CONFIDENT": "50",
    "TBDPEN_T5_N_BOUNDARY": "100",
    # Runtime controls are enabled only by this suite.  They make every row,
    # including Full, use deterministic router inference and the same dedicated
    # residual-training RNG without changing the ordinary runner defaults.
    "TBDPEN_T5_DETERMINISTIC_ROUTE": "1",
    "TBDPEN_T5_ROUTER_SEED": "42",
    "TBDPEN_T5_DIRECTED_RECLAIM": "0",
}

EXPERT_OVERRIDES: dict[str, dict[str, str]] = {
    "full": {},
    # Uniform per-example token-mean CE. Geometry stays initialized so C1 is
    # identical; only weighting and adaptive smoothing cease to affect the loss.
    "ce_only": {
        "TBDPEN_T5_WEIGHT_STRENGTH": "0",
        "TBDPEN_T5_LABEL_SMOOTHING": "0",
    },
    "no_rarity": {
        "TBDPEN_T5_RARITY_GAMMA": "0",
    },
    # Remove both expert-side paths by which boundary geometry affects training.
    # Router witness settings intentionally remain at their full values.
    "no_boundary": {
        "TBDPEN_T5_BOUNDARY_LAMBDA": "0",
        "TBDPEN_T5_LABEL_SMOOTHING": "0",
    },
    # Base -> +geometry -> +DR ladder rung. Inherits every other geometry knob
    # from FULL_EXPERT_ENV and flips on Directed Reclaim only.
    "full_dr": {
        "TBDPEN_T5_DIRECTED_RECLAIM": "1",
    },
}


def expert_environment(name: str) -> dict[str, str]:
    if name not in EXPERT_OVERRIDES:
        raise ValueError(f"Unknown expert variant {name!r}")
    resolved = dict(FULL_EXPERT_ENV)
    resolved.update(EXPERT_OVERRIDES[name])
    return resolved


@dataclass(frozen=True)
class RouterPreset:
    name: str
    K: int
    shrinkage: str
    score_dist: str
    router_mode: str
    partition_mode: str = "kmeans"
    partition_seed: int = 42
    topology_k: int = 8
    boundary_thresh: float = 0.8
    residual_hidden: int = 128
    residual_lr: float = 1e-3
    residual_epochs: int = 5
    eta_boundary: float = 0.5
    n_confident: int = 50
    n_boundary: int = 100
    til_degradation: bool = False
    tilt_objective: str = "none"
    tilt_lr: float = 5e-3
    tilt_epochs: int = 50
    tilt_tau: float = 1.0
    tilt_lambda: float = 1.0
    tilt_weight_decay: float = 1e-4
    stability_samples_per_task: int = 50


ROUTER_PRESETS: dict[str, RouterPreset] = {
    "full": RouterPreset(
        name="full",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="full",
    ),
    # Clean nested router ladder. These controls change exactly one layer at a
    # time and are opt-in; they are not added to the paper's seven-row suite.
    # The four ``statistical_k*`` rows form the K_max rung of that ladder: they
    # are byte-identical except for ``K``, so a sweep over K=1,3,5,10 moves the
    # per-task mixture budget and nothing else (same shrinkage, same Student-t
    # score, same score-only mode, no pseudo-core and no witnesses). K=5 stays
    # the frozen base every other router row is compared against.
    "statistical_k1": RouterPreset(
        name="statistical_k1",
        K=1,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="score",
        n_confident=0,
        n_boundary=0,
    ),
    "statistical_k3": RouterPreset(
        name="statistical_k3",
        K=3,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="score",
        n_confident=0,
        n_boundary=0,
    ),
    "statistical_k5": RouterPreset(
        name="statistical_k5",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="score",
        n_confident=0,
        n_boundary=0,
    ),
    "statistical_k10": RouterPreset(
        name="statistical_k10",
        K=10,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="score",
        n_confident=0,
        n_boundary=0,
    ),
    # Clean distribution/shrinkage controls for the statistical router.  These
    # deliberately stay in score-only mode so that each row changes exactly
    # one assumption relative to ``statistical_k5``.
    "gaussian_k5": RouterPreset(
        name="gaussian_k5",
        K=5,
        shrinkage="ss_diag",
        score_dist="gaussian",
        router_mode="score",
        n_confident=0,
        n_boundary=0,
    ),
    "student_k5_no_shrinkage": RouterPreset(
        name="student_k5_no_shrinkage",
        K=5,
        shrinkage="none",
        score_dist="student_t",
        router_mode="score",
        n_confident=0,
        n_boundary=0,
    ),
    "random_k5": RouterPreset(
        name="random_k5",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="score",
        partition_mode="random_balanced",
        n_confident=0,
        n_boundary=0,
    ),
    "residual_k5": RouterPreset(
        name="residual_k5",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="residual",
        n_boundary=0,
    ),
    "graph_k5": RouterPreset(
        name="graph_k5",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="full",
        n_boundary=0,
    ),
    "witness_k5": RouterPreset(
        name="witness_k5",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="full",
        n_boundary=100,
    ),
    # Replacement routing study. Every learned row uses the same task-local
    # scalar head and the same statistical K=5 base. No legacy residual MLP,
    # Bhattacharyya graph feature, or boundary soft-target enters these modes.
    "proper_logistic": RouterPreset(
        name="proper_logistic",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="tilt",
        tilt_objective="proper_logistic",
        n_confident=0,
        n_boundary=0,
    ),
    "ocrg_observed_only": RouterPreset(
        name="ocrg_observed_only",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="tilt",
        tilt_objective="observed_only",
        n_confident=0,
        n_boundary=0,
    ),
    "ocrg_stability_only": RouterPreset(
        name="ocrg_stability_only",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="tilt",
        tilt_objective="stability_only",
        n_confident=0,
        n_boundary=0,
    ),
    "ocrg_no_trust_region": RouterPreset(
        name="ocrg_no_trust_region",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="tilt",
        tilt_objective="no_trust_region",
        tilt_tau=0.0,
        n_confident=0,
        n_boundary=0,
    ),
    "ocrg_full": RouterPreset(
        name="ocrg_full",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="tilt",
        tilt_objective="full",
        n_confident=0,
        n_boundary=0,
    ),
    # EPI-like control used when removing the complete SigRoute router
    # contribution: one diagonal Gaussian, no shrinkage, no learned residual.
    "simple": RouterPreset(
        name="simple",
        K=1,
        shrinkage="none",
        score_dist="gaussian",
        router_mode="score",
        n_confident=0,
        n_boundary=0,
    ),
    # Replace the Student-t scoring family by its diagonal Gaussian analogue
    # in both scoring and confident pseudo-core generation.
    "gaussian_score": RouterPreset(
        name="gaussian_score",
        K=5,
        shrinkage="ss_diag",
        score_dist="gaussian",
        router_mode="full",
    ),
    # Residual capacity and pseudo-core remain, while graph features and witness
    # samples are excluded from the router. The graph itself is still retained by
    # the full expert bank and therefore can continue to define C2 geometry.
    "no_topology_witness": RouterPreset(
        name="no_topology_witness",
        K=5,
        shrinkage="ss_diag",
        score_dist="student_t",
        router_mode="residual",
        n_boundary=0,
    ),
}


@dataclass(frozen=True)
class AblationRow:
    name: str
    expert_variant: str
    router_variant: str
    description: str


ABLATION_ROWS: dict[str, AblationRow] = {
    "no_c1": AblationRow(
        "no_c1", "full", "simple", "replace the full SigRoute router with an EPI-like control"
    ),
    "no_c2": AblationRow(
        "no_c2", "ce_only", "full", "uniform CE expert bank with the full router"
    ),
    "no_c1_no_c2": AblationRow(
        "no_c1_no_c2", "ce_only", "simple", "EPI-like router with the uniform CE expert bank"
    ),
    "gaussian": AblationRow(
        "gaussian", "full", "gaussian_score", "Gaussian score in place of Student-t"
    ),
    "no_topology": AblationRow(
        "no_topology", "full", "no_topology_witness", "residual router without graph features/witnesses"
    ),
    "no_rarity": AblationRow(
        "no_rarity", "no_rarity", "full", "expert loss without rarity weighting"
    ),
    "no_boundary": AblationRow(
        "no_boundary", "no_boundary", "full", "expert loss without boundary weighting or smoothing"
    ),
}

# Additional opt-in controls for deciding whether router layers should remain.
# Keeping this registry separate preserves ``--ablation all`` and the published
# seven-row summary exactly as before.
LEGACY_ROUTER_CONTROL_ROWS: dict[str, AblationRow] = {
    name: AblationRow(name, "full", name, description)
    for name, description in (
        ("statistical_k1", "single-component Student-t statistical router"),
        ("statistical_k5", "five-component Student-t statistical router"),
        ("random_k5", "random-balanced five-component capacity control"),
        ("residual_k5", "statistical K=5 plus residual without graph features"),
        ("graph_k5", "statistical K=5 plus graph residual without witnesses"),
        ("witness_k5", "full nested router with graph and witnesses"),
    )
}

# The active replacement ladder. Statistical K=5 is the frozen base; the five
# learned rows use matched scalar-head capacity and isolate objective terms.
ROUTER_CONTROL_ROWS: dict[str, AblationRow] = {
    name: AblationRow(name, "full", name, description)
    for name, description in (
        ("statistical_k5", "five-component Student-t statistical router"),
        ("gaussian_k5", "clean five-component diagonal-Gaussian score control"),
        ("student_k5_no_shrinkage", "Student-t K=5 without scale shrinkage"),
        ("proper_logistic", "task-local proper-logistic capacity control"),
        ("ocrg_observed_only", "observed conditional regret plus trust region"),
        ("ocrg_stability_only", "new-node capture stability plus trust region"),
        ("ocrg_no_trust_region", "conditional regret and stability without KL trust region"),
        ("ocrg_full", "observed conditional-regret routing with capture stability"),
    )
}

# Opt-in expert-ladder rung (Base -> +geometry -> +DR). Kept out of
# ABLATION_ROWS so ``--ablation all`` and summarize_t5_ablations.py stay
# exactly as before; reachable only via an explicit --ablation plus_dr.
EXPERT_LADDER_ROWS: dict[str, AblationRow] = {
    "plus_dr": AblationRow(
        "plus_dr",
        "full_dr",
        "simple",
        "Base->+geometry->+DR ladder, DR rung; simple router fixed",
    ),
}


def ablation_row(name: str) -> AblationRow:
    if name in ABLATION_ROWS:
        return ABLATION_ROWS[name]
    if name in ROUTER_CONTROL_ROWS:
        return ROUTER_CONTROL_ROWS[name]
    if name in EXPERT_LADDER_ROWS:
        return EXPERT_LADDER_ROWS[name]
    raise KeyError(name)

EXPERT_RUN_KEY = {
    "full": "full",
    "ce_only": "expert_ce_only",
    "no_rarity": "expert_no_rarity",
    "no_boundary": "expert_no_boundary",
    "full_dr": "expert_full_dr",
}

ROUTER_RUN_KEY = {
    "full": "full",
    "simple": "router_simple",
    "gaussian_score": "router_gaussian_score",
    "no_topology_witness": "router_no_topology_witness",
    **{name: f"router_{name}" for name in ROUTER_CONTROL_ROWS},
}

ABLATION_ALIASES = {
    "_c1": "no_c1",
    "minus_c1": "no_c1",
    "_c2": "no_c2",
    "minus_c2": "no_c2",
    "_c1_c2": "no_c1_no_c2",
    "no_c1_c2": "no_c1_no_c2",
    "both_off": "no_c1_no_c2",
    "no_topology_witness": "no_topology",
    "no_boundary_expert": "no_boundary",
}


def normalize_ablation(value: str) -> str:
    key = str(value).strip().lower().replace("-", "_")
    key = ABLATION_ALIASES.get(key, key)
    if key in {"full", "all"}:
        return key
    if key not in ABLATION_ROWS and key not in ROUTER_CONTROL_ROWS and key not in EXPERT_LADDER_ROWS:
        valid = ", ".join(["full", *ABLATION_ROWS, *ROUTER_CONTROL_ROWS, *EXPERT_LADDER_ROWS, "all"])
        raise ValueError(f"Unknown T5 ablation {value!r}; expected one of: {valid}")
    return key


# benchmark + short tag per canonical order; suffixes must keep matching the
# run names already trained on disk (sigroute_t5l_superni_order1_s42, ...,
# sigroute_t5l_long_order3_s42), so this mapping is append-only.
_ORDER_TAGS: dict[str, tuple[str, str]] = {
    "superni_order1": ("superni", "order1"),
    "superni_order2": ("superni", "order2"),
    "long_order3": ("long", "order3"),
    "long_order4": ("long", "order4"),
}


def order_tag(order: str) -> str:
    return _ORDER_TAGS[normalize_order(order)][1]


def order_benchmark(order: str) -> str:
    return _ORDER_TAGS[normalize_order(order)][0]


def planned_run_names(prefix: str, order: str, seed: int) -> Mapping[str, str]:
    benchmark, tag = _ORDER_TAGS[normalize_order(order)]
    suffix = f"t5l_{benchmark}_{tag}_s{int(seed)}"
    return {
        "full": f"{prefix}_{suffix}",
        "router_full_offline": f"{prefix}_router_full_offline_{suffix}",
        "expert_ce_only": f"{prefix}_bank_ce_only_{suffix}",
        "expert_no_rarity": f"{prefix}_bank_no_rarity_{suffix}",
        "expert_no_boundary": f"{prefix}_bank_no_boundary_{suffix}",
        "expert_full_dr": f"{prefix}_bank_full_dr_{suffix}",
        "router_simple": f"{prefix}_router_simple_{suffix}",
        "router_gaussian_score": f"{prefix}_router_gaussian_score_{suffix}",
        "router_no_topology_witness": f"{prefix}_router_no_topology_witness_{suffix}",
        **{
            f"router_{name}": f"{prefix}_router_{name}_{suffix}"
            for name in ROUTER_CONTROL_ROWS
        },
        **{
            f"eval_{name}": f"{prefix}_abl_{name}_{suffix}"
            for name in (*ABLATION_ROWS, *ROUTER_CONTROL_ROWS, *EXPERT_LADDER_ROWS)
        },
    }

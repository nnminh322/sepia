import string
import sys
from collections import Counter
from pathlib import Path

try:
    from rouge import rouge_scorer
except ImportError:  # pragma: no cover - compatibility fallback
    try:
        # vendored google rouge now lives INSIDE this repo (sepia/rouge, copied from
        # gainlora/src/rouge — byte-identical to the baseline's scorer, use_stemmer=True)
        _sepia_root = Path(__file__).resolve().parents[3]
        if str(_sepia_root) not in sys.path:
            sys.path.insert(0, str(_sepia_root))
        from rouge import rouge_scorer
    except ImportError:
        try:
            vendored_rouge_parent = Path(__file__).resolve().parents[4] / "new_gainlora" / "src"
            if str(vendored_rouge_parent) not in sys.path:
                sys.path.insert(0, str(vendored_rouge_parent))
            from rouge import rouge_scorer
        except ImportError:
            rouge_scorer = None

if rouge_scorer is None:  # pragma: no cover
    # LOUD: unstemmed hand-rolled rougeL is NOT protocol-identical to the GainLoRA
    # baseline (vendored google rouge, use_stemmer=True). Numbers scored this way
    # must not sit in the same table as baseline numbers.
    print("[metrics] WARNING: vendored rouge NOT found -> UNSTEMMED fallback rougeL "
          "(not comparable to GainLoRA protocol). Fix: keep sepia/rouge/ in the repo.")


def normalize_answer(text: str) -> str:
    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(char for char in value if char not in exclude)

    def lower(value: str) -> str:
        return value.lower()

    return white_space_fix(remove_punc(lower(text)))


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall)


def _tokenize(text: str) -> list[str]:
    return normalize_answer(text).split()


def _lcs_len(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for tok_a in a:
        current = [0]
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge1_score(prediction: str, ground_truth: str) -> float:
    if rouge_scorer is not None:
        scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
        scores = scorer.score(prediction=prediction, target=ground_truth)
        return scores["rouge1"].fmeasure

    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(ground_truth)
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum(min(pred_counts[tok], ref_counts[tok]) for tok in pred_counts)
    precision = _safe_div(overlap, len(pred_tokens))
    recall = _safe_div(overlap, len(ref_tokens))
    return _f1(precision, recall)


def rougeL_score(prediction: str, ground_truth: str) -> float:
    if rouge_scorer is not None:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(prediction=prediction, target=ground_truth)
        return scores["rougeL"].fmeasure

    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(ground_truth)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_len(pred_tokens, ref_tokens)
    precision = _safe_div(lcs, len(pred_tokens))
    recall = _safe_div(lcs, len(ref_tokens))
    return _f1(precision, recall)


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: list[str]) -> float:
    return max(metric_fn(prediction, ground_truth) for ground_truth in ground_truths)


def compute_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    if len(predictions) != len(references):
        raise ValueError(
            f"# of predictions {len(predictions)} doesn't match # of references {len(references)}."
        )
    if not references:
        return {"exact_match": 0.0, "rouge1": 0.0, "eval_rougeL": 0.0}

    exact_match = 0.0
    rouge1 = 0.0
    rougeL = 0.0
    for prediction, reference in zip(predictions, references):
        ground_truths = [reference]
        exact_match += metric_max_over_ground_truths(
            exact_match_score,
            prediction=prediction,
            ground_truths=ground_truths,
        )
        rouge1 += metric_max_over_ground_truths(
            rouge1_score,
            prediction=prediction,
            ground_truths=ground_truths,
        )
        rougeL += metric_max_over_ground_truths(
            rougeL_score,
            prediction=prediction,
            ground_truths=ground_truths,
        )

    scale = 100.0 / len(references)
    return {
        "exact_match": round(exact_match * scale, 4),
        "rouge1": round(rouge1 * scale, 4),
        "eval_rougeL": round(rougeL * scale, 4),
    }


def compute_grouped_metrics(
    predictions: list[str],
    references: list[str],
    groups: list[str],
) -> dict[str, float]:
    if not (len(predictions) == len(references) == len(groups)):
        raise ValueError("predictions, references, and groups must have the same length")

    grouped_examples: dict[str, list[tuple[str, str]]] = {}
    for prediction, reference, group in zip(predictions, references, groups):
        grouped_examples.setdefault(group, []).append((prediction, reference))

    results: dict[str, float] = {}
    for group, group_examples in grouped_examples.items():
        group_predictions, group_references = zip(*group_examples)
        group_metrics = compute_metrics(list(group_predictions), list(group_references))
        for metric_name, metric_value in group_metrics.items():
            results[f"{metric_name}_for_{group}"] = metric_value
    return results

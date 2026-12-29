#!/usr/bin/env python3
"""TRACE/SEEKR task metrics and result-file helpers.

The public TRACE/SEEKR code writes inference outputs as:
    {"eval": {...}, "prompts": [...], "results": [...], "labels": [...]}

This module keeps that interface local to this repository so the TRACE runner can
evaluate mixed-task outputs without depending on another repo checkout.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

try:
    from datasets import load_metric
except Exception:  # pragma: no cover - optional parity dependency
    load_metric = None

try:
    from fuzzywuzzy import fuzz
except Exception:  # pragma: no cover - optional parity dependency
    fuzz = None

try:
    from nltk.translate.bleu_score import sentence_bleu
except Exception:  # pragma: no cover - optional parity dependency
    sentence_bleu = None

try:
    from rouge import Rouge
except Exception:  # pragma: no cover - optional parity dependency
    Rouge = None


TRACE_TASK_METRICS = {
    "C-STANCE": "accuracy",
    "FOMC": "accuracy",
    "MeetingBank": "rouge-L",
    "Py150": "similarity",
    "ScienceQA": "accuracy",
    "NumGLUE-cm": "accuracy",
    "NumGLUE-ds": "accuracy",
    "20Minuten": "sari",
}

# Long Sequence (Razdaibiedina et al.) shares this dispatch with TRACE but is a
# 15-task classification benchmark scored by exact string match.  Without an
# explicit entry its tasks fall through to the generic ROUGE-L fallback in
# evaluate_task, which silently reports the wrong metric.
LONG_SEQUENCE_TASK_METRICS = {
    task: "accuracy"
    for task in (
        "mnli",
        "cb",
        "wic",
        "copa",
        "qqp",
        "boolq",
        "rte",
        "imdb",
        "yelp",
        "amazon",
        "sst2",
        "dbpedia",
        "agnews",
        "multirc",
        "yahoo",
    )
}
TRACE_TASK_METRICS.update(LONG_SEQUENCE_TASK_METRICS)

TRACE_TASK_METRIC_NOTES = {
    "C-STANCE": "classification; main metric is answer accuracy",
    "FOMC": "classification; main metric is answer accuracy",
    "MeetingBank": "summarization; main metric is ROUGE-L",
    "Py150": "code generation; main metric is fuzzy code similarity",
    "ScienceQA": "multiple-choice QA with rationale; main metric is answer accuracy, text metrics are auxiliary rationale scores",
    "NumGLUE-cm": "numeric QA; main metric is exact answer accuracy",
    "NumGLUE-ds": "numeric QA; main metric is exact answer accuracy",
    "20Minuten": "text simplification; main metric is SARI",
}

TRACE_ORDERS = {
    "order1": [
        "C-STANCE",
        "FOMC",
        "MeetingBank",
        "Py150",
        "ScienceQA",
        "NumGLUE-cm",
        "NumGLUE-ds",
        "20Minuten",
    ],
    "order2": [
        "NumGLUE-cm",
        "NumGLUE-ds",
        "FOMC",
        "20Minuten",
        "C-STANCE",
        "Py150",
        "MeetingBank",
        "ScienceQA",
    ],
}

TRACE_ORDER_ALIASES = {
    "trace": "order1",
    "trace1": "order1",
    "tracer1": "order1",
    "canonical": "order1",
    "standard": "order1",
    "trace2": "order2",
    "tracer2": "order2",
}

TRACE_ORDER_EPOCHS = {
    # SEEKR/TRACE common settings.
    "order1": [5, 5, 5, 5, 5, 5, 10, 5],
    "order2": [10, 10, 10, 5, 5, 5, 5, 5],
}


def resolve_trace_order(order: str) -> list[str]:
    key = str(order).strip().lower()
    key = TRACE_ORDER_ALIASES.get(key, key)
    if key not in TRACE_ORDERS:
        known = sorted(set(TRACE_ORDERS) | set(TRACE_ORDER_ALIASES))
        raise ValueError(f"Unknown TRACE order {order!r}. Known orders: {known}")
    return list(TRACE_ORDERS[key])


def resolve_trace_epochs(order: str) -> list[int]:
    key = str(order).strip().lower()
    key = TRACE_ORDER_ALIASES.get(key, key)
    return list(TRACE_ORDER_EPOCHS[key])


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.split(r"\s|\.", str(text)) if tok]


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu_score(reference: str, hypothesis: str, gram: int) -> float:
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0
    if sentence_bleu is not None:
        return float(sentence_bleu([ref_tokens], hyp_tokens, tuple([1.0 / gram] * gram)))

    log_precision = 0.0
    for n in range(1, gram + 1):
        hyp_counts = _ngrams(hyp_tokens, n)
        ref_counts = _ngrams(ref_tokens, n)
        total = sum(hyp_counts.values())
        clipped = sum(min(count, ref_counts[ng]) for ng, count in hyp_counts.items())
        precision = _safe_div(clipped, total)
        if precision == 0.0:
            return 0.0
        log_precision += (1.0 / gram) * math.log(precision)

    if len(hyp_tokens) > len(ref_tokens):
        brevity_penalty = 1.0
    else:
        brevity_penalty = math.exp(1.0 - _safe_div(len(ref_tokens), len(hyp_tokens)))
    return brevity_penalty * math.exp(log_precision)


def calculate_bleu(predictions: list[str], labels: list[str], gram: int) -> float:
    scores = [
        bleu_score(label, pred, gram)
        for pred, label in zip(predictions, labels)
        if pred != "" and label != ""
    ]
    return _safe_div(sum(scores), len(predictions))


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


def rouge_l_score(reference: str, prediction: str) -> float:
    if Rouge is not None:
        try:
            return float(
                Rouge(metrics=["rouge-l"])
                .get_scores(reference, prediction, avg=True)["rouge-l"]["f"]
            )
        except ValueError:
            return 0.0

    ref_tokens = str(reference).split()
    pred_tokens = str(prediction).split()
    if not ref_tokens or not pred_tokens:
        return 0.0
    lcs = _lcs_len(ref_tokens, pred_tokens)
    precision = _safe_div(lcs, len(pred_tokens))
    recall = _safe_div(lcs, len(ref_tokens))
    return _safe_div(2 * precision * recall, precision + recall)


def calculate_rouge(predictions: list[str], labels: list[str]) -> float:
    scores = [
        rouge_l_score(label, pred)
        for pred, label in zip(predictions, labels)
        if pred != "" and label != ""
    ]
    return _safe_div(sum(scores), len(predictions))


def calculate_accuracy(predictions: list[str], labels: list[str]) -> float:
    correct = 0
    for pred, label in zip(predictions, labels):
        if pred != "" and label != "" and pred == label:
            correct += 1
    return _safe_div(correct, len(predictions))


def calculate_fuzz(predictions: list[str], labels: list[str]) -> float:
    scores = []
    for pred, label in zip(predictions, labels):
        if pred != "" and label != "":
            if fuzz is not None:
                scores.append(float(fuzz.ratio(pred, label)))
            else:
                scores.append(100.0 * SequenceMatcher(None, pred, label).ratio())
    return _safe_div(sum(scores), len(predictions))


def _sari_ngram_score(source: str, prediction: str, label: str, n: int) -> float:
    src = _ngrams(str(source).split(), n)
    pred = _ngrams(str(prediction).split(), n)
    ref = _ngrams(str(label).split(), n)

    add_pred = +(pred - src)
    add_ref = +(ref - src)
    add_good = add_pred & add_ref
    add_p = _safe_div(sum(add_good.values()), sum(add_pred.values()))
    add_r = _safe_div(sum(add_good.values()), sum(add_ref.values()))
    add_f = _safe_div(2 * add_p * add_r, add_p + add_r)

    keep_pred = pred & src
    keep_ref = ref & src
    keep_good = keep_pred & keep_ref
    keep_p = _safe_div(sum(keep_good.values()), sum(keep_pred.values()))
    keep_r = _safe_div(sum(keep_good.values()), sum(keep_ref.values()))
    keep_f = _safe_div(2 * keep_p * keep_r, keep_p + keep_r)

    del_pred = +(src - pred)
    del_ref = +(src - ref)
    del_good = del_pred & del_ref
    del_p = _safe_div(sum(del_good.values()), sum(del_pred.values()))

    return (add_f + keep_f + del_p) / 3.0


def calculate_sari(prompts: list[str], predictions: list[str], labels: list[str]) -> float:
    if load_metric is not None:
        try:
            sari = load_metric("sari")
            return float(
                sari.compute(
                    sources=prompts,
                    predictions=predictions,
                    references=[[label] for label in labels],
                )["sari"]
            )
        except Exception:
            pass

    scores = []
    for source, pred, label in zip(prompts, predictions, labels):
        ngram_scores = [_sari_ngram_score(source, pred, label, n) for n in range(1, 5)]
        scores.append(100.0 * sum(ngram_scores) / 4.0)
    return _safe_div(sum(scores), len(predictions))


def _first_char_or_space(text: str) -> str:
    text = str(text)
    return text[0] if text else " "


def postprocess_prediction(prediction: str, task: str) -> str:
    answer = str(prediction).replace("：", ":")
    if task == "ScienceQA":
        if "\nAnswer:" in answer:
            answer = answer.split("\nAnswer:", 1)[1].strip()
        elif answer.startswith("Answer:"):
            answer = answer.split("Answer:", 1)[1].strip()

        if "\nReasoning:" in answer:
            answer_part, reasoning_part = answer.split("\nReasoning:", 1)
            answer_part = answer_part.strip()
            reasoning_part = reasoning_part.strip()
            answer = f"{answer_part[0] if answer_part else ' '}\n{reasoning_part}"
        else:
            answer = answer.strip()
        return answer or " "

    if "\nReasoning:" in answer:
        answer = answer.split("\nReasoning:", 1)[0].strip()
    elif "\nAnswer:" in answer:
        answer = answer.split("\nAnswer:", 1)[1].strip()
    elif "\n回答:" in answer:
        answer = answer.split("\n回答:", 1)[1].strip()
    elif "\n答案:" in answer:
        answer = answer.split("\n答案:", 1)[1].strip()
    else:
        answer = answer.strip()

    if not answer:
        answer = " "
    elif task in {"C-STANCE", "FOMC"}:
        answer = answer[0]
    return answer


def postprocess_py150(code: str) -> str:
    code = str(code).replace("<NUM_LIT>", "0").replace("<STR_LIT>", "").replace("<CHAR_LIT>", "")
    pattern = re.compile(r"<(STR|NUM|CHAR)_LIT:(.*?)>", re.S)
    for kind, value in re.findall(pattern, code):
        code = code.replace(f"<{kind}_LIT:{value}>", value)
    return code


def evaluate_task(
    task: str,
    predictions: list[str],
    labels: list[str],
    prompts: list[str] | None = None,
    postprocess: bool = True,
) -> dict[str, float]:
    if task not in TRACE_TASK_METRICS:
        if len(predictions) != len(labels):
            raise ValueError(f"Prediction/label length mismatch: {len(predictions)} vs {len(labels)}")
        preds = [postprocess_prediction(p, task) for p in predictions] if postprocess else list(predictions)
        try:
            from src.sigroute.evaluation.metrics_text import compute_metrics as _cm
            m = _cm(preds, labels)
            rouge_l = m["eval_rougeL"] / 100.0
        except Exception:
            rouge_l = calculate_rouge(preds, labels)
        return {"rouge-L": rouge_l}
    if len(predictions) != len(labels):
        raise ValueError(f"Prediction/label length mismatch: {len(predictions)} vs {len(labels)}")
    prompts = prompts or [""] * len(predictions)
    preds = [postprocess_prediction(p, task) for p in predictions] if postprocess else list(predictions)

    if task == "C-STANCE":
        preds = [_first_char_or_space(p) for p in preds]
        return {"accuracy": calculate_accuracy(preds, labels)}
    if task == "FOMC":
        preds = [_first_char_or_space(p) for p in preds]
        return {"accuracy": calculate_accuracy(preds, labels)}
    if task == "ScienceQA":
        pred_answers = [_first_char_or_space(p) for p in preds]
        label_answers = [_first_char_or_space(label) for label in labels]
        pred_reasons = [p[2:] if len(p) > 2 else " " for p in preds]
        label_reasons = [label[2:] if len(label) > 2 else " " for label in labels]
        return {
            "bleu-1": calculate_bleu(pred_reasons, label_reasons, 1),
            "bleu-4": calculate_bleu(pred_reasons, label_reasons, 4),
            "rouge-L": calculate_rouge(pred_reasons, label_reasons),
            "accuracy": calculate_accuracy(pred_answers, label_answers),
        }
    if task == "MeetingBank":
        return {
            "bleu-1": calculate_bleu(preds, labels, 1),
            "bleu-4": calculate_bleu(preds, labels, 4),
            "rouge-L": calculate_rouge(preds, labels),
        }
    if task == "Py150":
        pred_code = [postprocess_py150(p) for p in preds]
        label_code = [postprocess_py150(label) for label in labels]
        return {"similarity": calculate_fuzz(pred_code, label_code)}
    if task in {"NumGLUE-cm", "NumGLUE-ds"}:
        return {"accuracy": calculate_accuracy(preds, labels)}
    if task == "20Minuten":
        return {
            "bleu-1": calculate_bleu(preds, labels, 1),
            "bleu-4": calculate_bleu(preds, labels, 4),
            "rouge-L": calculate_rouge(preds, labels),
            "sari": calculate_sari(prompts, preds, labels),
        }
    if TRACE_TASK_METRICS.get(task) == "accuracy":
        return {"accuracy": calculate_accuracy(preds, labels)}
    raise AssertionError("unreachable")


def main_task_score(task: str, metrics: dict[str, float]) -> float:
    """Return normalized main task score in [0, 1] when possible."""
    if task not in TRACE_TASK_METRICS:
        value = float(metrics.get("rouge-L", 0.0))
        return value * 0.01 if value > 1.0 else value
    key = TRACE_TASK_METRICS[task]
    value = float(metrics[key])
    return value * 0.01 if value > 1.0 else value


def build_prediction_payload(
    task: str,
    prompts: list[str],
    predictions: list[str],
    labels: list[str],
    postprocess: bool = True,
) -> dict[str, Any]:
    metrics = evaluate_task(task, predictions, labels, prompts, postprocess=postprocess)
    return {
        "eval": metrics,
        "score": main_task_score(task, metrics),
        "prompts": prompts,
        "results": predictions,
        "labels": labels,
    }


def save_prediction_file(
    path: str | Path,
    task: str,
    prompts: list[str],
    predictions: list[str],
    labels: list[str],
    postprocess: bool = True,
) -> dict[str, Any]:
    payload = build_prediction_payload(task, prompts, predictions, labels, postprocess=postprocess)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        json.dump(payload, fout, ensure_ascii=False, indent=2)
    return payload


RESULT_RE = re.compile(r"results-(\d+)-(\d+)-(.+)\.json$")


def parse_result_name(path: str | Path) -> tuple[int, int, str]:
    match = RESULT_RE.match(Path(path).name)
    if not match:
        raise ValueError(f"Expected results-<round>-<task_id>-<task>.json: {path}")
    return int(match.group(1)), int(match.group(2)), match.group(3)


def load_prediction_file(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fin:
        return json.load(fin)


def evaluate_prediction_file(
    path: str | Path,
    postprocess: bool = True,
    rewrite: bool = False,
) -> dict[str, Any]:
    round_id, task_id, task = parse_result_name(path)
    data = load_prediction_file(path)
    prompts = [str(x) for x in data.get("prompts", [])]
    predictions = [str(x) for x in data.get("results", data.get("predictions", []))]
    labels = [str(x) for x in data.get("labels", data.get("ground_truths", []))]
    if not prompts:
        prompts = [""] * len(predictions)
    metrics = evaluate_task(task, predictions, labels, prompts, postprocess=postprocess)
    score = main_task_score(task, metrics)
    if rewrite:
        data["eval"] = metrics
        data["score"] = score
        with open(path, "w", encoding="utf-8") as fout:
            json.dump(data, fout, ensure_ascii=False, indent=2)
    return {
        "round": round_id,
        "task_id": task_id,
        "task": task,
        "metrics": metrics,
        "score": score,
        "path": str(path),
    }


def summarize_prediction_dir(
    prediction_dir: str | Path,
    task_order: list[str] | None = None,
    postprocess: bool = True,
    rewrite: bool = False,
) -> dict[str, Any]:
    files = sorted(Path(prediction_dir).glob("results-*.json"))
    if not files:
        raise ValueError(f"No TRACE result files found in {prediction_dir}")

    parsed_results = [
        evaluate_prediction_file(path, postprocess=postprocess, rewrite=rewrite)
        for path in files
    ]
    if task_order is None:
        num_tasks = max(max(r["round"], r["task_id"]) for r in parsed_results) + 1
        tasks = [""] * num_tasks
    else:
        tasks = list(task_order)
        num_tasks = len(tasks)

    matrix = [[0.0 for _ in range(num_tasks)] for _ in range(num_tasks)]
    for result in parsed_results:
        task_id = result["task_id"]
        round_id = result["round"]
        if task_id >= num_tasks or round_id >= num_tasks:
            continue
        matrix[task_id][round_id] = result["score"] * 100.0
        if task_order is None:
            tasks[task_id] = result["task"]

    available_pairs = {
        (result["round"], result["task_id"])
        for result in parsed_results
    }
    latest_round = max(result["round"] for result in parsed_results)
    # Only a contiguous prefix is a valid continual matrix.  Treating a later
    # complete row as sufficient when an earlier diagonal/row is missing would
    # silently corrupt FT/BWT while leaving final OP apparently usable.
    complete_rounds = []
    for round_id in range(min(latest_round, num_tasks - 1) + 1):
        if not all(
            (round_id, task_id) in available_pairs
            for task_id in range(round_id + 1)
        ):
            break
        complete_rounds.append(round_id)
    if not complete_rounds:
        raise ValueError(
            "No complete continual-evaluation round was found; "
            "round 0 must contain its current-task prediction."
        )
    latest_complete_round = complete_rounds[-1]
    seen_count = min(latest_complete_round + 1, num_tasks)
    completed = len(complete_rounds) == num_tasks

    final_scores = [matrix[i][-1] for i in range(num_tasks)]
    diagonal_scores = [matrix[i][i] for i in range(num_tasks)]
    full_run_op = _safe_div(sum(final_scores), num_tasks)
    full_run_bwt = _safe_div(
        sum(final_scores[i] - diagonal_scores[i] for i in range(num_tasks)),
        num_tasks,
    )
    full_run_bwt_paper = _safe_div(
        sum(final_scores[i] - diagonal_scores[i] for i in range(max(num_tasks - 1, 0))),
        max(num_tasks - 1, 1),
    )
    full_run_ft = _safe_div(
        sum(
            max(matrix[i][i : num_tasks - 1]) - final_scores[i]
            for i in range(max(num_tasks - 1, 0))
        ),
        max(num_tasks - 1, 1),
    )

    current_scores = [matrix[i][latest_complete_round] for i in range(seen_count)]
    current_diagonal_scores = [matrix[i][i] for i in range(seen_count)]
    current_op = _safe_div(sum(current_scores), seen_count)
    current_bwt = _safe_div(
        sum(current_scores[i] - current_diagonal_scores[i] for i in range(seen_count)),
        seen_count,
    )
    current_bwt_paper = _safe_div(
        sum(
            current_scores[i] - current_diagonal_scores[i]
            for i in range(max(seen_count - 1, 0))
        ),
        max(seen_count - 1, 1),
    )
    current_ft = _safe_div(
        sum(
            max(matrix[i][i:latest_complete_round]) - current_scores[i]
            for i in range(max(seen_count - 1, 0))
        ),
        max(seen_count - 1, 1),
    )
    return {
        "tasks": tasks,
        "completed": completed,
        "latest_round": latest_round,
        "latest_complete_round": latest_complete_round,
        "has_partial_latest_round": latest_complete_round != latest_round,
        "seen_count": seen_count,
        "task_main_metrics": {
            task: TRACE_TASK_METRICS.get(task, "")
            for task in tasks
        },
        "task_metric_notes": {
            task: TRACE_TASK_METRIC_NOTES.get(task, "")
            for task in tasks
        },
        "matrix": matrix,
        "final_scores": final_scores,
        "diagonal_scores": diagonal_scores,
        "current_scores": current_scores,
        "current_diagonal_scores": current_diagonal_scores,
        "OP": current_op,
        "FT": current_ft,
        "BWT": current_bwt,
        "BWT_paper": current_bwt_paper,
        "final_OP_full_run": full_run_op,
        "final_FT_full_run": full_run_ft,
        "final_BWT_full_run": full_run_bwt,
        "final_BWT_paper_full_run": full_run_bwt_paper,
        "files": parsed_results,
    }


def write_summary(path: str | Path, summary: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        json.dump(summary, fout, ensure_ascii=False, indent=2)

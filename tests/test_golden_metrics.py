"""E5 -- golden metric vectors (records CURRENT behaviour, R-6 / R-24).

`rougeL_score` has 0/12 statement coverage in the existing 74 tests.  It routes
through the vendored `sepia/rouge/` scorer with `use_stemmer=True`; if that
package ever stops being importable (moved, re-nested, `parents[N]` off by one)
`baseline_metrics` falls back to a hand-rolled UNSTEMMED implementation that
merely *prints* a warning.  Every ROUGE-L number in the paper then changes with
no exception raised.  Measured on the pairs below: 7 of 10 values change.

`TRACE_TASK_METRICS` carries the same class of silent failure (R-24): the
`update(LONG_SEQUENCE_TASK_METRICS)` at import time is what keeps the 15 Long
Sequence tasks on `accuracy`; losing that side effect silently re-scores them
with ROUGE-L.

These vectors are the CURRENT values, not desired ones.
"""

import sys
from pathlib import Path

import pytest

from src.sigroute.evaluation import metrics_text as bm
from src.sigroute.evaluation.metrics_trace import (
    LONG_SEQUENCE_TASK_METRICS,
    TRACE_TASK_METRICS,
)


def _root() -> Path:
    """Repo root.  A function, not a module-level constant: L4/R-23."""
    return Path(__file__).resolve().parents[1]

# (prediction, ground_truth) -- chosen so that stemming changes the answer.
GOLDEN_PAIRS = [
    ("the cats were running quickly", "the cat runs quick"),
    ("studies studied studying", "study study study"),
    ("A refund was requested by the customers", "customer requests refunds"),
    ("dogs barked loudly", "dog barks loud"),
    ("The movie was terrible", "The movie was terrible"),
    ("organizations organizing organized", "organization organize organizes"),
    ("yes", "Yes."),
    ("no", "yes"),
    ("horrible acting and boring plots", "horrible act and boring plot"),
    ("she replied to the emails", "reply email"),
]

# vendored google rouge, use_stemmer=True  <- the protocol-correct values
GOLDEN_ROUGEL = [
    0.666667, 1.0, 0.2, 0.666667, 1.0, 1.0, 1.0, 0.0, 1.0, 0.571429,
]
GOLDEN_ROUGE1 = [
    0.666667, 1.0, 0.6, 0.666667, 1.0, 1.0, 1.0, 0.0, 1.0, 0.571429,
]
GOLDEN_EXACT_MATCH = [
    False, False, False, False, True, False, True, False, False, False,
]

# what the unstemmed fallback would produce for the same pairs -- pinned so the
# test fails loudly instead of quietly agreeing with the wrong implementation.
FALLBACK_ROUGEL = [
    0.222222, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.6, 0.0,
]


def test_vendored_rouge_scorer_is_the_one_in_use():
    """R-6: the fallback path must never be what scores a paper number."""
    assert bm.rouge_scorer is not None, (
        "vendored rouge is not importable -> baseline_metrics silently switched "
        "to the UNSTEMMED fallback; every rougeL number changes without error"
    )
    # The vendored copy lives in a directory called `rouge/` inside the repo;
    # anything else (site-packages, ../new_gainlora/src) is a different scorer.
    # Compared structurally, not by absolute path: verify/run_all.sh runs the
    # suite from a mirror of the tree at a different root.
    scorer_path = Path(bm.rouge_scorer.__file__)
    assert scorer_path.name == "rouge_scorer.py", scorer_path
    assert scorer_path.parent.name == "rouge", scorer_path
    assert "site-packages" not in scorer_path.parts, scorer_path
    assert "new_gainlora" not in scorer_path.parts, scorer_path


def test_golden_rougeL_vector():
    got = [round(bm.rougeL_score(p, g), 6) for p, g in GOLDEN_PAIRS]
    assert got == GOLDEN_ROUGEL


def test_golden_rouge1_vector():
    got = [round(bm.rouge1_score(p, g), 6) for p, g in GOLDEN_PAIRS]
    assert got == GOLDEN_ROUGE1


def test_golden_exact_match_vector():
    got = [bool(bm.exact_match_score(p, g)) for p, g in GOLDEN_PAIRS]
    assert got == GOLDEN_EXACT_MATCH


# The tests above import metrics_text the way every other test does, which means
# conftest.py has already put the repo root on sys.path -- so `from rouge import
# rouge_scorer` succeeds on the FIRST try and the `parents[N]` fallback that this
# file exists to protect is never executed.  Measured during wave 2A: breaking
# that index on purpose left all 21 tests here green while a plain interpreter
# scored [0.222222, 0.0, 0.0] where it should score [0.666667, 1.0, 0.666667].
# So the anchor is exercised in a child interpreter that does NOT have the repo
# root on sys.path -- the situation the fallback was written for.
_ANCHOR_PROBE = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('_mt', {path!r})
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print('@@' + json.dumps({{
    'scorer': None if m.rouge_scorer is None else m.rouge_scorer.__file__,
    'rougeL': [round(m.rougeL_score(p, g), 6) for p, g in {pairs!r}],
}}))
"""


def test_the_file_relative_rouge_anchor_actually_resolves():
    """R-6/R-7: the one check that fails when parents[N] is off by one."""
    import json
    import subprocess

    module = _root() / "src/sigroute/evaluation/metrics_text.py"
    code = _ANCHOR_PROBE.format(path=str(module), pairs=GOLDEN_PAIRS)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, cwd=str(_root().parent))
    assert out.returncode == 0, out.stderr
    payload = json.loads(
        next(l for l in out.stdout.splitlines() if l.startswith("@@"))[2:])
    assert payload["scorer"] is not None, (
        "with the repo root OFF sys.path the vendored-rouge fallback did not "
        "resolve -- parents[N] in metrics_text.py is wrong for where the file "
        f"now sits.\nchild stdout:\n{out.stdout}"
    )
    assert Path(payload["scorer"]).parent.name == "rouge", payload["scorer"]
    assert payload["rougeL"] == GOLDEN_ROUGEL, payload["rougeL"]


def test_golden_rougeL_is_not_the_unstemmed_fallback():
    got = [round(bm.rougeL_score(p, g), 6) for p, g in GOLDEN_PAIRS]
    differing = sum(1 for a, b in zip(got, FALLBACK_ROUGEL) if a != b)
    assert differing == 7, (
        "these pairs are the stemming tripwire; if they stop separating the two "
        f"implementations the golden loses its power (differing={differing})"
    )


@pytest.mark.parametrize("task", sorted(LONG_SEQUENCE_TASK_METRICS))
def test_long_sequence_tasks_keep_accuracy_metric(task):
    """R-24: import-time update() must survive any split of trace_metrics.py."""
    assert TRACE_TASK_METRICS.get(task) == "accuracy"


def test_trace_task_metric_table_golden():
    assert len(LONG_SEQUENCE_TASK_METRICS) == 15
    assert TRACE_TASK_METRICS["yahoo"] == "accuracy"
    assert TRACE_TASK_METRICS["MeetingBank"] == "rouge-L"
    assert TRACE_TASK_METRICS["Py150"] == "similarity"
    assert TRACE_TASK_METRICS["20Minuten"] == "sari"

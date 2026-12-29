"""E1 -- golden end-to-end routing on synthetic embeddings (records CURRENT behaviour).

The existing 74 tests pin exactly 5 golden numbers, all of them inside the
shrinkage/copula helpers.  Nothing pins an actual *routing decision*, so a
refactor of the signature/copula/router stack (waves 5-6, and the 0/58-statement
`training_geometry` region) can move every route and stay green.

This file fixes the whole path -- `add_task` -> statistics fit -> component
partition -> graph rebuild -> `route_debug` -- for a fixed synthetic corpus and
a fixed seed, in four router configurations plus a save/load round trip
(the substitute for the checkpoint round-trip gate: there are 0 checkpoints on
this machine).

Digests were measured on the code as it stands; they are a description of the
present, not a specification of the desired.  Reproducible across independent
processes (verified twice).
"""

import hashlib

import numpy as np
import pytest
import torch

from src.sigroute.router.legacy_sepia import SEPIARouter
from src.sigroute.router.router import TBDPENRouter

D = 16
TASKS = ("alpha", "beta", "gamma")
TRAIN_N = 80
BUILD_SEED = 1234


def _cloud(seed: int, n: int, dim: int, shift: float = 3.0) -> np.ndarray:
    """Synthetic embedding cloud whose mean is shifted along one axis."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, D)).astype(np.float32)
    x[:, dim] += shift
    return x


def _probe() -> np.ndarray:
    """Two held-out points from each task's cloud, in task order."""
    return np.concatenate([_cloud(900 + i, 2, i) for i in range(len(TASKS))], axis=0)


def _build_tbdpen(**kwargs) -> TBDPENRouter:
    torch.manual_seed(BUILD_SEED)
    router = TBDPENRouter(
        d=D,
        shrinkage="ss_diag",
        deterministic_inference=True,
        partition_seed=42,
        device="cpu",
        **kwargs,
    )
    for i, task in enumerate(TASKS):
        router.add_task(task, _cloud(100 + i, TRAIN_N, i))
    return router


def _sha(values) -> str:
    arr = np.round(np.asarray(values, dtype=np.float64), 9)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _snapshot(debug: dict) -> dict:
    return {
        "ids": [str(x) for x in debug["task_ids"]],
        "slots": [int(x) for x in debug["slot_idxs"]],
        "n_tasks": int(debug["n_tasks"]),
        "anchor_sha": _sha(debug["anchor_logits"]),
        "final_sha": _sha(debug["final_logits"]),
        "post_sha": _sha(debug["posteriors"]),
    }


EXPECTED_IDS = ["alpha", "alpha", "beta", "beta", "gamma", "gamma"]
EXPECTED_SLOTS = [0, 0, 1, 1, 2, 2]

GOLDEN = {
    "score": {
        "kwargs": dict(K=1, router_mode="score"),
        "ncomp": [1, 1, 1],
        "graph_edges": 6,
        "anchor_sha": "375e1838786f416fc29228f04e04821afbcf5c13a97651ebd0216253dcc3a3cf",
        "final_sha": "375e1838786f416fc29228f04e04821afbcf5c13a97651ebd0216253dcc3a3cf",
        "post_sha": "92b319bcee97da8ed64aa15f472fb27370631520968ce368aba0f9661890eadf",
        "anchor_row0": [-1.338333, -1.967001, -1.714084],
        "post_row0": [0.450435, 0.240218, 0.309347],
    },
    "full": {
        "kwargs": dict(K=1, router_mode="full"),
        "ncomp": [1, 1, 1],
        "graph_edges": 6,
        "anchor_sha": "375e1838786f416fc29228f04e04821afbcf5c13a97651ebd0216253dcc3a3cf",
        "final_sha": "375e1838786f416fc29228f04e04821afbcf5c13a97651ebd0216253dcc3a3cf",
        "post_sha": "92b319bcee97da8ed64aa15f472fb27370631520968ce368aba0f9661890eadf",
        "anchor_row0": [-1.338333, -1.967001, -1.714084],
        "post_row0": [0.450435, 0.240218, 0.309347],
    },
    "copula_rank2": {
        "kwargs": dict(K=1, router_mode="copula", copula_rank=2),
        "ncomp": [1, 1, 1],
        "graph_edges": 6,
        "anchor_sha": "3f7ada6dcbb4a839916a4d9933158d46d209c3531bc1a612c3e5d8d4381af0d0",
        "final_sha": "3c9f4375d1b90aab9051a5bb3a82801fdacccef1180b503b9665d28894d8f8d4",
        "post_sha": "3fee171942a7f847359ee3556fba3b7c1600ca915431dd1df3519befbe142d7b",
        "anchor_row0": [-1.338333, -1.967002, -1.714084],
        "post_row0": [0.451607, 0.23391, 0.314483],
    },
    "multi_random_balanced": {
        "kwargs": dict(
            K=3,
            router_mode="score",
            til_degradation=False,
            partition_mode="random_balanced",
        ),
        "ncomp": [3, 3, 3],
        "graph_edges": 72,
        "anchor_sha": "50a392d73b5dc2df7debee858e2b0262eaef1e8d47b8ef7fc55f321f593ac684",
        "final_sha": "50a392d73b5dc2df7debee858e2b0262eaef1e8d47b8ef7fc55f321f593ac684",
        "post_sha": "9a623a69f62a4156b14cb1cde07b63d01c86a6db94ccf7eef5a50f27525931a2",
        "anchor_row0": [-1.352546, -1.920078, -1.687749],
        "post_row0": [0.43819, 0.24842, 0.31339],
    },
    # Reaches sklearn.cluster.KMeans.  Like the pre-existing suite, this needs
    # OMP_NUM_THREADS=1 exported before the interpreter starts, otherwise
    # sklearn/cluster/_kmeans.py segfaults on this macOS box.  verify/run_all.sh
    # and every documented pytest invocation export it.
    "multi_kmeans": {
        "kwargs": dict(
            K=3,
            router_mode="score",
            til_degradation=False,
            partition_mode="kmeans",
        ),
        "ncomp": [3, 3, 3],
        "graph_edges": 72,
        "anchor_sha": "6cb69a7d020de720531c06e6ca90d8754ca9d6258ead7b85057dffae2cabcfa8",
        "final_sha": "6cb69a7d020de720531c06e6ca90d8754ca9d6258ead7b85057dffae2cabcfa8",
        "post_sha": "04e4023f0f89fd240ff45603655ea2f361e50998ca1d104476155426925a6de8",
        "anchor_row0": [-1.356433, -1.947934, -1.634504],
        "post_row0": [0.432762, 0.239532, 0.327706],
    },
}


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_golden_tbdpen_route(case):
    spec = GOLDEN[case]
    router = _build_tbdpen(**spec["kwargs"])
    debug = router.route_debug(_probe())
    snap = _snapshot(debug)

    assert snap["ids"] == EXPECTED_IDS
    assert snap["slots"] == EXPECTED_SLOTS
    assert snap["n_tasks"] == len(TASKS)
    assert snap["anchor_sha"] == spec["anchor_sha"]
    assert snap["final_sha"] == spec["final_sha"]
    assert snap["post_sha"] == spec["post_sha"]

    anchor_row0 = [round(float(v), 6) for v in np.asarray(debug["anchor_logits"])[0]]
    post_row0 = [round(float(v), 6) for v in np.asarray(debug["posteriors"])[0]]
    assert anchor_row0 == spec["anchor_row0"]
    assert post_row0 == spec["post_row0"]


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_golden_tbdpen_geometry(case):
    """Component partition and the neighbourhood graph are part of the route."""
    spec = GOLDEN[case]
    router = _build_tbdpen(**spec["kwargs"])
    assert [len(router.signatures[t].components) for t in TASKS] == spec["ncomp"]
    assert sum(len(v) for v in router._graph.values()) == spec["graph_edges"]
    assert list(router.signatures.keys()) == list(TASKS)


def test_golden_route_debug_keys():
    """R-14b: the route_debug dict is a data interface for 4 modules + 2 tests."""
    debug = _build_tbdpen(**GOLDEN["copula_rank2"]["kwargs"]).route_debug(_probe())
    for key in (
        "anchor_logits",
        "final_logits",
        "task_id_list",
        "task_ids",
        "nearest_task",
        "n_tasks",
        "posteriors",
        "slot_idxs",
        "confidence_ratio",
        "uncertainty",
    ):
        assert key in debug, key
    assert list(debug["task_id_list"]) == list(TASKS)


def test_golden_router_save_load_roundtrip(tmp_path):
    """Substitute for the checkpoint gate: 0 real checkpoints exist locally."""
    router = _build_tbdpen(**GOLDEN["copula_rank2"]["kwargs"])
    probe = _probe()
    before = _snapshot(router.route_debug(probe))

    target = tmp_path / "sepia_router"
    router.save(str(target))

    torch.manual_seed(4321)  # deliberately a different seed for the fresh shell
    reloaded = TBDPENRouter(d=D, device="cpu", deterministic_inference=True)
    reloaded.load(str(target))
    after = _snapshot(reloaded.route_debug(probe))

    assert after == before
    assert after["anchor_sha"] == GOLDEN["copula_rank2"]["anchor_sha"]
    assert after["final_sha"] == GOLDEN["copula_rank2"]["final_sha"]


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_golden_router_save_load_roundtrip_every_config(case, tmp_path):
    """Đợt 6 gate: fit -> save -> load -> route must be identical, per config.

    The single-config round trip above only exercised `copula_rank2`.  The wave
    that moves TBDPENRouter (and with it the on-disk save/load code) has to prove
    the artifact still round-trips in every mode the golden corpus covers,
    including the two multi-component partitions.
    """
    spec = GOLDEN[case]
    router = _build_tbdpen(**spec["kwargs"])
    probe = _probe()
    before = _snapshot(router.route_debug(probe))

    target = tmp_path / "sepia_router"
    router.save(str(target))

    torch.manual_seed(4321)
    reloaded = TBDPENRouter(d=D, device="cpu", deterministic_inference=True)
    reloaded.load(str(target))
    after = _snapshot(reloaded.route_debug(probe))

    assert after == before
    assert after["anchor_sha"] == spec["anchor_sha"]
    assert after["final_sha"] == spec["final_sha"]
    assert after["post_sha"] == spec["post_sha"]
    # the geometry the router routes on must survive the round trip too
    assert [len(reloaded.signatures[t].components) for t in TASKS] == spec["ncomp"]
    assert sum(len(v) for v in reloaded._graph.values()) == spec["graph_edges"]
    assert list(reloaded.signatures.keys()) == list(TASKS)


# --- legacy SEPIARouter -------------------------------------------------------
# Only the statistics-derived outputs are pinned.  `final_logits`/`posteriors`
# there flow through randomly initialised, untrained MLPs, so their values track
# torch's RNG stream and module construction order rather than the routing logic.
SEPIA_GOLDEN_ANCHOR_SHA = (
    "e5fa99e1b231d78497dc8be4626db021c49e5f39fba1d50503777c47f2203001"
)
SEPIA_GOLDEN_ANCHOR_ROW0 = [-6.601295, -17.715734, -12.836335]


def test_golden_sepia_router_anchor_logits():
    torch.manual_seed(BUILD_SEED)
    router = SEPIARouter(d=D, K=1, device="cpu", partition_seed=42)
    for i, task in enumerate(TASKS):
        router.add_task(task, _cloud(100 + i, TRAIN_N, i))
    router.eval()
    with torch.no_grad():
        debug = router.route_debug(_probe())

    assert [str(x) for x in debug["task_ids"]] == EXPECTED_IDS
    assert [int(x) for x in debug["slot_idxs"]] == EXPECTED_SLOTS
    assert _sha(debug["anchor_logits"]) == SEPIA_GOLDEN_ANCHOR_SHA
    row0 = [round(float(v), 6) for v in np.asarray(debug["anchor_logits"])[0]]
    assert row0 == SEPIA_GOLDEN_ANCHOR_ROW0
    assert list(router.signatures.keys()) == list(TASKS)

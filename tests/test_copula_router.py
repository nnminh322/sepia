"""Integrity tests for the closed-form copula router (SigRoute).

These assert the online router is a FAITHFUL, LEAK-FREE port of the paper method:
  * byte-for-byte parity with the trusted offline reference;
  * the Woodbury correction equals the dense-matrix Gaussian copula log-density;
  * rank 0 reduces to the factorized Student-t score EXACTLY (nesting);
  * append-only: fitting a new task never changes an old task's factor or score;
  * save/load preserves the factor (no silent rank-0 fallback across a reload);
  * copula routing trains NO parameters (energy head untouched, no synthetic
    samples).
"""
import numpy as np
import pytest

from src.sigroute.copula.factor import fit_factor
from src.sigroute.copula.gaussianize import student_latent
from src.sigroute.signature.scoring import component_raw_logpdf
from src.sigroute.router.router import BayesianPrototypeComponent, TBDPENRouter


def _emb(n, d, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def _copula_router(d, rank, seed=42):
    # til_degradation=False keeps K>1 so multi-component components are exercised.
    return TBDPENRouter(
        d=d, K=2, til_degradation=False, router_mode="copula",
        copula_rank=rank, partition_seed=seed, device="cpu",
    )


# ── correctness of the Woodbury correction against a dense reference ──────────
def test_correction_matches_dense_gaussian_copula():
    rng = np.random.default_rng(0)
    n, d, r = 60, 14, 4
    g = rng.standard_normal((n, d))
    factor = fit_factor(g, r, d)
    assert factor.rank == r
    # R = D + B B^T ; the pilot's own self-test identity.
    dense = np.diag(1.0 / factor.inv_diag) + factor.basis @ factor.basis.T
    sign, logdet = np.linalg.slogdet(dense)
    assert sign > 0
    assert abs(factor.logdet - float(logdet)) < 1e-8
    r_inv = np.linalg.inv(dense)
    probe = rng.standard_normal((11, d))
    reference = -0.5 * logdet - 0.5 * np.einsum(
        "bi,ij,bj->b", probe, r_inv - np.eye(d), probe, optimize=True
    )
    assert np.allclose(factor.correction(probe), reference, atol=1e-8)


def test_rank0_correction_is_exactly_zero():
    rng = np.random.default_rng(1)
    factor = fit_factor(rng.standard_normal((60, 10)), 0, 10)
    assert factor.rank == 0
    g = rng.standard_normal((9, 10))
    assert np.array_equal(factor.correction(g), np.zeros(9))


# ── r=0 nesting: corrected score reduces to the factorized statistical score ──
def test_router_rank0_equals_factorized_statistical_score():
    d = 16
    r0 = _copula_router(d, rank=0)
    r8 = _copula_router(d, rank=8)
    for t in range(3):
        e = _emb(80, d, seed=100 + t)
        r0.add_task(f"task{t}", e)
        r8.add_task(f"task{t}", e)
    probe = _emb(25, d, seed=999)

    rank0_a, corrected_a = r0._copula_scores(probe)
    # copula_rank=0 => no factor fitted => corrected == factorized, exactly.
    assert np.array_equal(corrected_a, rank0_a)

    rank0_b, corrected_b = r8._copula_scores(probe)
    # Same signatures => identical factorized (rank-0) channel.
    assert np.allclose(rank0_b, rank0_a, atol=1e-9)
    assert np.isfinite(corrected_b).all()

    # The factorized channel must equal the independent expert_logit path
    # (cross-check the nesting invariant against a different implementation).
    for ti, eid in enumerate(r8._expert_ids):
        stats = r8._stats[eid]
        for i in range(probe.shape[0]):
            assert abs(rank0_b[i, ti] - stats.expert_logit(probe[i])) < 1e-6


# ── append-only: an old task's factor and score are immutable ────────────────
def test_append_only_old_task_untouched():
    d = 16
    router = _copula_router(d, rank=8)
    router.add_task("t0", _emb(80, d, seed=1))
    probe = _emb(12, d, seed=7)
    before = [
        (c.copula_factor.rank, c.copula_factor.inv_diag.copy(),
         c.copula_factor.basis.copy(), float(c.copula_factor.logdet))
        for c in router._stats["t0"].components
    ]
    _, corr_before = router._copula_scores(probe)
    t0_score_before = corr_before[:, 0].copy()

    router.add_task("t1", _emb(80, d, seed=2))  # add a later task

    after = [
        (c.copula_factor.rank, c.copula_factor.inv_diag,
         c.copula_factor.basis, float(c.copula_factor.logdet))
        for c in router._stats["t0"].components
    ]
    for b, a in zip(before, after):
        assert b[0] == a[0]
        assert np.array_equal(b[1], a[1])
        assert np.array_equal(b[2], a[2])
        assert b[3] == a[3]
    _, corr_after = router._copula_scores(probe)
    assert np.array_equal(corr_after[:, 0], t0_score_before)


# ── save/load preserves the factor (no silent rank-0 fallback on reload) ─────
def test_copula_save_load_roundtrip(tmp_path):
    d = 16
    router = _copula_router(d, rank=8)
    for t in range(3):
        router.add_task(f"task{t}", _emb(80, d, seed=10 + t))
    probe = _emb(20, d, seed=555)
    ids_before, _ = router.route(probe)
    _, corr_before = router._copula_scores(probe)

    router.save(str(tmp_path))
    reloaded = _copula_router(d, rank=8)
    reloaded.load(str(tmp_path))
    assert reloaded.router_mode == "copula"
    # Every restored component must carry a rank>0 factor (else reload reverted).
    for stats in reloaded._stats.values():
        for c in stats.components:
            assert c.copula_factor is not None and c.copula_factor.rank > 0

    ids_after, _ = reloaded.route(probe)
    _, corr_after = reloaded._copula_scores(probe)
    assert np.array_equal(ids_before, ids_after)
    assert np.allclose(corr_before, corr_after, atol=1e-9)


# ── copula routing is training-free: no parameter is updated ─────────────────
def test_copula_optimize_residual_is_noop():
    d = 16
    router = TBDPENRouter(
        d=d, K=1, til_degradation=True, router_mode="copula",
        copula_rank=8, device="cpu",
    )
    router.add_task("t0", _emb(80, d, seed=3))
    router.add_task("t1", _emb(80, d, seed=4))
    before = [p.detach().clone() for p in router.energy_scorer.parameters()]
    out = router.optimize_residual(h_current=_emb(80, d, seed=5), current_task_id="t1")
    assert out == {}
    after = [p.detach().clone() for p in router.energy_scorer.parameters()]
    for b, a in zip(before, after):
        assert bool((b == a).all())
    assert len(router.tilt_heads) == 0  # no tilt heads created in copula mode


# ── byte-for-byte parity with the trusted offline reference ──────────────────
def test_parity_with_offline_pilot():
    try:
        from run_copula_routing_pilot import (
            _component_raw_logpdf as pilot_raw,
            _fit_factor as pilot_fit,
            _student_latent as pilot_latent,
        )
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"offline pilot not importable here: {exc}")

    rng = np.random.default_rng(0)
    d = 12
    rows = rng.standard_normal((50, d))
    comp = BayesianPrototypeComponent(
        mu=rows.mean(axis=0),
        var=rows.var(axis=0, ddof=1),
        n=50,
        pi=0.5,
        samples=rows,
    )
    eps = 1e-7

    g_new, g_old = student_latent(rows, comp, eps), pilot_latent(rows, comp, eps)
    assert np.array_equal(g_new, g_old)

    f_new, f_old = fit_factor(g_new, 5, d), pilot_fit(g_old, 5, d)
    assert f_new.rank == f_old.rank
    assert np.allclose(f_new.inv_diag, f_old.inv_diag)
    assert np.allclose(f_new.basis, f_old.basis)
    assert abs(f_new.logdet - f_old.logdet) < 1e-12

    probe = rng.standard_normal((7, d))
    gp = student_latent(probe, comp, eps)
    assert np.allclose(f_new.correction(gp), f_old.correction(gp), atol=1e-12)
    assert np.array_equal(component_raw_logpdf(probe, comp), pilot_raw(probe, comp))

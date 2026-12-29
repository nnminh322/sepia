"""Pins for the split of the router into src/sigroute/{router,signature,copula}/.

The split left three things that a later edit could silently break, so each one
is pinned here:

1. VARIANCE_FLOOR exists twice on purpose.  src/sigroute/signature/shrinkage.py
   owns it for the new package (§2.0 rule 1: two destination files read it), and
   src/sigroute/router/router.py keeps its own literal, which
   tests/test_tbdpen_router_regressions.py imports by name.  If the two ever
   drift, components would be floored at one value and _shrink_diag_np at
   another, with NO exception raised.

2. router.py re-binds names it does not define (``_fallback_kmeans_labels``,
   ``CopulaFactor``, ...) from the signature/ and copula/ modules.  A re-bind
   that silently points at a different object -- a copy, a wrapper -- would keep
   every import green while changing behaviour, so the pins are identity
   (``is``), not equality.

3. The sklearn KMeans guard and its only consumer stayed together (§2.0 rule 3).
   tests/test_tbdpen_router_regressions.py patches KMeans; that patch target is
   only correct while BayesianPrototypeStatistics.fit resolves KMeans in the very
   module the patch names.

Wave 2A deleted the four ``src/core/*.py`` re-export shims (copula_factor,
sepia_router, tbdpen_router, directed_reclaimability) and repointed every
importer at the real module, so the tests that existed only to describe the
shims are gone.  What they were really protecting -- the identities above, the
one-way import direction, and the fact that a patch has to name the module the
consumer resolves in -- is asserted below against the real modules instead.
"""
import ast
from unittest.mock import patch

import numpy as np

import src.sigroute.copula.factor as copula_factor
import src.sigroute.copula.gaussianize as copula_gaussianize
import src.sigroute.router.legacy_sepia as legacy_sepia_module
import src.sigroute.router.router as router_module
import src.sigroute.signature.component as signature_component
import src.sigroute.signature.partition as signature_partition
import src.sigroute.signature.scoring as signature_scoring
import src.sigroute.signature.shrinkage as signature_shrinkage


def test_variance_floor_has_exactly_one_value():
    assert signature_shrinkage.VARIANCE_FLOOR == 1e-8
    assert router_module.VARIANCE_FLOOR == signature_shrinkage.VARIANCE_FLOOR


def test_router_module_rebinds_the_moved_objects_by_identity():
    assert router_module._fallback_kmeans_labels is signature_partition._fallback_kmeans_labels
    assert router_module._normalize_partition_mode is signature_partition._normalize_partition_mode
    assert router_module._random_balanced_labels is signature_partition._random_balanced_labels
    assert router_module._normalize_score_dist is signature_scoring._normalize_score_dist
    assert router_module._student_logpdf_diag_np is signature_scoring._student_logpdf_diag_np
    assert router_module._student_logpdf_diag_torch is signature_scoring._student_logpdf_diag_torch
    assert router_module._ss_diag_intensity_np is signature_shrinkage._ss_diag_intensity_np
    assert router_module._shrink_diag_np is signature_shrinkage._shrink_diag_np
    assert router_module.BayesianPrototypeComponent is signature_component.BayesianPrototypeComponent
    assert router_module.CopulaFactor is copula_factor.CopulaFactor
    assert router_module._copula_fit_factor is copula_factor.fit_factor
    assert router_module._copula_student_latent is copula_gaussianize.student_latent
    assert router_module._copula_raw_logpdf is signature_scoring.component_raw_logpdf
    assert router_module._copula_logsumexp is signature_scoring.logsumexp_rows


def _module_level_bindings(module):
    """Every name src/<module>.py itself defines at module level.

    def/class, module-level assignment targets, and names bound inside a
    module-level ``try: import ...`` guard.  Library imports are excluded on
    purpose.
    """
    tree = ast.parse(open(module.__file__, encoding="utf-8").read())
    names = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.Try):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    names += [a.asname or a.name for a in inner.names]
    return sorted(set(names))


def test_the_moved_router_modules_still_define_every_name_they_own():
    """No name may have been dropped on the way into src/sigroute/router/.

    A forgotten one is an ImportError only on the branch that reads it, and the
    residual router in particular is only reached by ablation runs that no test
    imports.
    """
    for module in (router_module, legacy_sepia_module):
        names = _module_level_bindings(module)
        assert names, module.__name__
        for name in names:
            assert hasattr(module, name), f"{module.__name__} lost {name}"


def test_kmeans_guard_and_its_consumer_stayed_in_the_same_module():
    # the name must be a module global of the module the consumer resolves in
    # (patchable), whether or not sklearn is installed here
    assert "KMeans" in vars(router_module)
    assert router_module.BayesianPrototypeStatistics.__module__ == "src.sigroute.router.router"
    assert router_module.BayesianPrototypeStatistics.fit.__module__ == "src.sigroute.router.router"


def test_patching_reaches_the_consumer_only_through_its_own_module():
    """Why tests/test_tbdpen_router_regressions.py patches src.sigroute.router.router.

    ``fit`` resolves ``KMeans`` in its own module globals, so that is the only
    name a patch can intercept.  Pinning the positive direction here keeps the
    regression test's target honest: if ``fit`` ever moved to another module and
    kept reading a re-bound ``KMeans``, this call count would drop to zero.
    """
    samples = np.arange(10 * 3, dtype=np.float64).reshape(10, 3)
    labels = np.repeat(np.arange(2), 5)

    with patch("src.sigroute.router.router.KMeans") as real_kmeans:
        real_kmeans.return_value.fit_predict.return_value = labels
        stats = router_module.BayesianPrototypeStatistics(
            task_id="task", til_degradation=False
        )
        stats.fit(samples, K=2, partition_mode="kmeans", partition_seed=19)
    real_kmeans.assert_called_once_with(n_clusters=2, random_state=19, n_init=10)


def test_new_package_imports_point_one_way_only():
    # every sigroute module must be importable without pulling src.core back in.
    # src.core no longer exists at all, so an import naming it is now a hard
    # ImportError rather than the cycle §2.0 rule 1 warned about -- the pin stays
    # because a re-created src/core/ would be the return of the second tree.
    for module in (
        router_module,
        legacy_sepia_module,
        copula_factor,
        copula_gaussianize,
        signature_partition,
        signature_scoring,
        signature_shrinkage,
        signature_component,
    ):
        source = open(module.__file__, encoding="utf-8").read()
        assert "src.core" not in source, module.__name__

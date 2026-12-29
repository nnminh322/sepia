"""DR admissibility gates -- # NOT IN §3.4 -- see appendix P1.1/P1.4/P1.5.

Đợt 7, REFACTOR_PLAN §2.1c.  §2.1c routes SEVEN things here; exactly ONE of them
is movable, and the report below is the whole reason this file is not silently
half-empty:

  MOVED HERE
    * ``should_initialize_training_topology`` (``directed_reclaimability.py:72``)
      -- a free function with no module-global dependency.

  NOT MOVED, and why (§2.0 rule 2 + L9: a method can only be relocated through a
  mixin, and a mixin changes the MRO, i.e. runtime, which no probe in verify/
  can measure):
    * ``DRConfig.tau_g``:55, ``.kappa_floor``:56, ``.temp``:69 -- dataclass
      FIELDS.  Detaching them would change ``DRConfig``'s signature and every
      ``DRConfig(...)`` call site.
    * ``DirectedReclaimController._g_ut``:157, ``._prepare``:175,
      ``.any_active``:189 -- bound methods/properties reading ``self.router``,
      ``self.cur_id``, ``self.cfg``, ``self.overlap``, ``self.active``.
    * the κ-floor veto at ``directed_reclaim_term``:321-322 -- two statements in
      the middle of a function body, not a symbol.
  All five stay in ``src/sigroute/expert/directed_teacher.py``.

The admissibility predicate itself is the pair gate g_ut >= tau_g plus the
κ-floor veto; neither is in the paper's §3.4, which is why this module carries
the NOT-IN-§3.4 header.
"""
from __future__ import annotations


def should_initialize_training_topology(
    do_train: bool,
    geometry_enabled: bool,
    dr_enabled: bool,
) -> bool:
    """Whether a trainer must append the current causal signature.

    Training needs it for either geometry weighting or DR.  Evaluation already
    loads a completed router checkpoint and must not append the current task.
    """
    return bool(do_train and (geometry_enabled or dr_enabled))

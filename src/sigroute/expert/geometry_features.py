"""§3.4 geometry features fed to the expert objective -- ⛔ EMPTY ON PURPOSE.

REFACTOR_PLAN §1.2 / E13 reserves this module for ``training_geometry``, and
places it under ``expert/`` rather than ``router/`` because its output is
consumed only by §3.4 code: ``src/sigroute/trainer/seq2seq.py`` and
``src/sigroute/trainer/causal.py``.  That placement judgement stands;
the move does not.

WHY NOTHING MOVED (§2.1b already flagged this as conditional -- "ở lại
router.py; NẾU tách được thì -> expert/geometry_features.py")
------------------------------------------------------------------------------
``training_geometry`` is ``TBDPENRouter.training_geometry`` -- a bound method
(``src/sigroute/router/router.py``, originally ``tbdpen_router.py:1132-1245``).
It reads router instance state throughout (``self._stats``, ``self._graph``,
``self._expert_ids``, the component tensors), so it is not a pure function of its
arguments and cannot become one without changing its signature -- which is a
logic change (R1), not a move.  Extracting it as a mixin is forbidden by L9.

It is also the single worst-measured symbol in the plan: ``0/58`` statements
covered.  A refactor there would be unverifiable by construction -- the tests
would stay green whatever it did.  §2.0 rule 2's fallback ("Ưu tiên: để nguyên")
applies with full force.

Canonical definition: ``src/sigroute/router/router.py``,
``TBDPENRouter.training_geometry``.

This module exists so the §1.2 tree is honest about the gap instead of hiding
it.  It is deliberately import-time inert: a module that did not exist before may
only carry literal constants at import time (L4/R-23,
``verify/ast_equiv.py --check-new-module-body``).
"""

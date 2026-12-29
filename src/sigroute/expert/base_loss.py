"""§3.4 per-sample base cross-entropy -- ⛔ EMPTY ON PURPOSE, DO NOT "FILL IT IN".

REFACTOR_PLAN §1.2 reserves this module for exactly two symbols:

    per_sample_ce_causal    <- src/sigroute/trainer/causal.py
                               ``TBDPENGuidedExpertMixin._per_sample_causal_ce``
    per_sample_ce_seq2seq   <- src/sigroute/trainer/seq2seq.py
                               ``T5SepiaTrainer._per_sample_seq2seq_ce``

NEITHER COULD MOVE IN ĐỢT 7, AND THE REASON IS NOT "WE RAN OUT OF TIME"
----------------------------------------------------------------------
Both are ``@staticmethod``s on a class, i.e. METHODS.  §2.0 rule 2 permits only
free functions and independent classes to move; a method can be relocated only
through a mixin, and L9 forbids mixins outright (a new base class changes the
MRO, which changes runtime, and nothing in ``verify/`` measures method
resolution order -- ``ast_equiv`` would report the class as merely "structurally
different" and a human would have to adjudicate it by eye).

The two mechanical alternatives are worse, not better:

  a) leave the body here and rebind in the class (``_per_sample_causal_ce =
     staticmethod(per_sample_ce_causal)``).  That replaces a ``FunctionDef`` in
     the class body with an ``Assign``, so ``verify/ast_equiv.py`` reports a
     structural diff on ``TBDPENGuidedExpertMixin`` -- a red gate (L11) bought
     for a cosmetic gain, in a region measured at 12.3 % coverage.
  b) copy the body here and keep the method too.  Two definitions of the loss
     that computes every reported number, drifting independently.  No.

So the canonical definitions stay where they are -- on their classes, in the
two trainer modules that moved whole:

  * ``src/sigroute/trainer/causal.py``  (was src/core/tbdpen_expert_optimization.py);
  * ``src/sigroute/trainer/seq2seq.py`` (was src/training/t5_sepia_trainer.py).

This module exists so the §1.2 tree is honest about the gap instead of hiding
it, and so Đợt 8 has a declared landing site if it ever proves the mixin safe.
It is deliberately import-time inert: a module that did not exist before may
only carry literal constants at import time (L4/R-23,
``verify/ast_equiv.py --check-new-module-body``).
"""

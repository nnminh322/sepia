"""Make the repository importable no matter where pytest is invoked from.

Without this file the tests only pass by accident of the current working
directory: `pytest` run from outside the repo fails to collect 7 modules with
`ModuleNotFoundError: No module named 'src'`.  Nothing else belongs here --
no fixtures, no configuration, no side effects beyond the sys.path inserts.

`entrypoints/` and `analysis/` are deliberately plain directories, not packages:
running `python entrypoints/run_t5_sepia_cl.py` puts that directory on
sys.path[0], which is how the scripts inside import each other by bare name.
Under pytest there is no such script directory, so the two entries below
reproduce exactly that lookup for `from run_t5_ablation_study import ...` and
friends.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

for _path in (ROOT, os.path.join(ROOT, "entrypoints"), os.path.join(ROOT, "analysis")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

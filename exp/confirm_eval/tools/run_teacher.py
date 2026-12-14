"""so101sim.tools.eval_expert (privileged teacher v1, render=False) from the frozen round-1 code snapshot, same CLI.
If $PROX_DIR is set, sort episodes additionally get evaluator-side arm proximity logging ($PROX_DIR/<cond>/<seed>.json).
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SNAP = TOOLS.parent / "code_r1"
sys.path.insert(0, str(SNAP))
sys.path.insert(0, str(TOOLS))

import so101sim  # noqa: E402
import so101sim.tools.eval_expert as EE  # noqa: E402  (snapshot code)
import prox_hooks  # noqa: E402,F401

assert Path(EE.__file__).resolve().is_relative_to(SNAP), EE.__file__
assert Path(so101sim.__file__).resolve().is_relative_to(SNAP), so101sim.__file__

if __name__ == "__main__":
    import os
    if os.environ.get("PROX_DIR"):
        EE._orig_run = EE._run
        EE._run = prox_hooks.run_expert_prox
    EE.main()

"""baseline/eval_baseline.py from the frozen round-1 code snapshot (exp/confirm_eval/code_r1), same CLI.
If $PROX_DIR is set, every episode additionally gets evaluator-side arm proximity logging (prox_hooks): side files in
$PROX_DIR/<seed>.json and an extra `arm_proximity` field in episodes_detail. Controller/evaluator code unchanged.
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SNAP = TOOLS.parent / "code_r1"
sys.path.insert(0, str(SNAP))
sys.path.insert(0, str(SNAP / "baseline"))
sys.path.insert(0, str(TOOLS))

import eval_baseline as EB  # noqa: E402  (snapshot code)
import prox_hooks  # noqa: E402,F401

assert Path(EB.__file__).resolve().is_relative_to(SNAP), EB.__file__

if __name__ == "__main__":
    import os
    if os.environ.get("PROX_DIR"):
        EB._orig_run_seed = EB._run_seed
        EB._run_seed = prox_hooks.run_seed_prox
    EB.main()

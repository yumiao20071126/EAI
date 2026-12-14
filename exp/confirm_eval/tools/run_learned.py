"""learn.evaluate from the frozen round-1 code snapshot (exp/confirm_eval/code_r1), same CLI as `python -m learn.evaluate`.
If $PROX_DIR is set, every episode additionally gets evaluator-side arm proximity logging (prox_hooks), written to
$PROX_DIR/<seed>.json; the evaluation itself (policy, env, episode loop, result record) is the unmodified learn.evaluate.
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SNAP = TOOLS.parent / "code_r1"
sys.path.insert(0, str(SNAP))
sys.path.insert(0, str(TOOLS))

import learn.evaluate as LE  # noqa: E402  (snapshot code)
import prox_hooks  # noqa: E402,F401

assert Path(LE.__file__).resolve().is_relative_to(SNAP), LE.__file__

if __name__ == "__main__":
    import os
    import tyro
    cfg = tyro.cli(LE.EvalConfig)
    if os.environ.get("PROX_DIR"):
        LE._orig_run_eval_episode = LE.run_eval_episode
        LE.run_eval_episode = prox_hooks.run_eval_episode_prox
    LE.evaluate(cfg)

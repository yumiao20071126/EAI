"""so101sim/tests/test_reactive.py recovery check (noisy 20-60-step prefix, then the expert alone; 20 seeds) for an
expert variant: python exp/teacher_v2/scripts/reactive_variant.py v2r"""
import sys
sys.path.insert(0, "/home/qhhu/yushi/proj")
import so101sim.tests.test_reactive as T  # noqa: E402
from so101sim import PerturbConfig, make_expert  # noqa: E402

variant = sys.argv[1]
T.make_expert = lambda task: make_expert(task, variant=variant)
print("variant", variant)
for task in ("lift", "stack", "sort"):
    T.recovery(task)
    T.recovery(task, pert=PerturbConfig.real())

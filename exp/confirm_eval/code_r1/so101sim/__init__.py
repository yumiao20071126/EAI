"""SO-101 dual-arm tabletop simulator (MuJoCo). See README.md."""
import os as _os

_os.environ.setdefault("MUJOCO_GL", "egl")

from .env import HOME, GRIPPER_OPEN, GRIPPER_CLOSED, PerturbConfig, SO101Env, make_env  # noqa: E402
from . import layout  # noqa: E402

try:
    from .expert import make_expert  # noqa: E402
except ImportError:  # pragma: no cover
    pass

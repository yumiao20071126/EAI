"""Keep the board layout importable on the console without installing MuJoCo."""
import os as _os
import sys as _sys
from importlib import import_module as _import_module

from . import layout

if _sys.platform.startswith("linux"):
    _os.environ.setdefault("MUJOCO_GL", "egl")
elif _sys.platform == "darwin":
    _os.environ.setdefault("MUJOCO_GL", "cgl")

__all__ = ["layout", "make_expert", "HOME", "GRIPPER_OPEN", "GRIPPER_CLOSED",
           "PerturbConfig", "SO101Env", "make_env"]

def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = ".expert" if name == "make_expert" else ".env"
    value = getattr(_import_module(module, __name__), name)
    globals()[name] = value
    return value

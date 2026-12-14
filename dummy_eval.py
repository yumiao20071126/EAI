"""Select this file in the Track 1 robot console. Keep its sibling packages together."""
from pathlib import Path
import sys

# The console imports by filename from an unrelated working directory.
_root = str(Path(__file__).resolve().parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from sim2real.adapter import DummyPolicy, DummyPolicyConfig

__all__ = ["DummyPolicy", "DummyPolicyConfig"]

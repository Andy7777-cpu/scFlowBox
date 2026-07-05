"""Compatibility wrapper for scripts that import gf0415 from the scripts directory."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scflowbox.gf0415 import *  # noqa: F401,F403

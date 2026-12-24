"""Make the reuse-server checkout importable.

The repo is not always installed in the environment running pytest, so the
tests import directly from the checkout.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # reuse-server/

for path in (str(ROOT), str(ROOT / "web")):
    if path not in sys.path:
        sys.path.insert(0, path)

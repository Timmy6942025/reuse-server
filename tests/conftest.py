"""Make the reuse-server checkout (and the sibling reusemac package) importable.

The repo is not always installed in the environment running pytest, so the
tests import directly from the checkout, like reusemac/tests does.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # reuse-server/
REUSEMAC = ROOT.parent / "reusemac"                     # sibling checkout

for path in (str(ROOT), str(REUSEMAC), str(ROOT / "web")):
    if path not in sys.path:
        sys.path.insert(0, path)

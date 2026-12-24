"""Compatibility shim: the YouTube adapter lives in the top-level youtube.py.

`web/dev_server.py` and older tests import `youtube` with `web/` on sys.path.
This loads the shared module from the repository root and replaces itself in
sys.modules, so every importer gets the same module object (and monkeypatches
in tests reach the code the CLI uses).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_TARGET = Path(__file__).resolve().parent.parent / "youtube.py"
_spec = importlib.util.spec_from_file_location("youtube", _TARGET)
if _spec is None or _spec.loader is None:  # pragma: no cover
    raise ImportError(f"cannot load the shared YouTube adapter from {_TARGET}")
_module = importlib.util.module_from_spec(_spec)
sys.modules["youtube"] = _module
_spec.loader.exec_module(_module)

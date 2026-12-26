"""Make the reuse-server checkout importable.

The repo is not always installed in the environment running pytest, so the
tests import directly from the checkout.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent          # reuse-server/

for path in (str(ROOT), str(ROOT / "web")):
    if path not in sys.path:
        sys.path.insert(0, path)


def pytest_collection_modifyitems(config, items):
    """Keep only one shard of the collected tests when REUSE_TEST_SHARD is set.

    CI runs `REUSE_TEST_SHARD=1/2` and `2/2` as separate jobs; unset (or empty)
    runs the full suite. Tests are interleaved by collection order so the slow
    and fast files land in both shards.
    """
    shard = os.environ.get("REUSE_TEST_SHARD", "").strip()
    if not shard:
        return
    index, total = (int(part) for part in shard.split("/", 1))
    if total < 1 or not 1 <= index <= total:
        raise pytest.UsageError(f"invalid REUSE_TEST_SHARD={shard!r}, expected INDEX/TOTAL")
    items[:] = [item for pos, item in enumerate(items) if pos % total == index - 1]

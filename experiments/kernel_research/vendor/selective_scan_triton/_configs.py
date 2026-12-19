"""Autotuning search space, read from configs.json (package data) so it can be tuned without code changes."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import triton


@lru_cache(maxsize=None)
def _load() -> dict:
    return json.loads(resources.files(__package__).joinpath("configs.json").read_text(encoding="utf-8"))


def scan_configs() -> list:
    return [triton.Config({"BLOCK_D": c["BLOCK_D"], "LOOP_STAGES": c.get("loop_stages", 1)}, num_warps=c["num_warps"])
            for c in _load()["selective_scan"]]


def conv_configs() -> list:
    return [triton.Config({"BLOCK_D": c["BLOCK_D"], "BLOCK_L": c["BLOCK_L"]}, num_warps=c["num_warps"])
            for c in _load()["causal_conv1d"]]


def chunked_configs() -> list:
    return [triton.Config({"BLOCK_D": c["BLOCK_D"], "T_CHUNK": c["T_CHUNK"]}, num_warps=c["num_warps"],
                          num_stages=c.get("num_stages", 1))
            for c in _load()["selective_scan_chunked"]]

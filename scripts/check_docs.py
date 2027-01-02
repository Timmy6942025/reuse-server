#!/usr/bin/env python3
"""Check that the docs match the shipped code (stdlib only).

Compares cli.py, batch_cost.py and web/dev_server.py against README.md,
skills/reuse/SKILL.md, skills/reuse-batch/SKILL.md, docs/engineering-log.md
and docs/performance.md. Prints PASS/FAIL lines with file:line for every
mismatch and exits 1 when anything drifted.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DOCS = [
    "README.md",
    "skills/reuse/SKILL.md",
    "skills/reuse-batch/SKILL.md",
    "docs/engineering-log.md",
    "docs/performance.md",
]
FLAG_DOCS = [
    "README.md",
    "skills/reuse/SKILL.md",
    "skills/reuse-batch/SKILL.md",
]
TRACKED_FLAGS = [
    "--out-ext",
    "--parallel",
    "--force",
    "--trust-existing",
    "--progress",
    "--skip-existing",
    "--preserve-tree",
    "--deployed",
    "--loudness",
    "--true-peak",
    "--eq",
    "--eq-bands",
    "--limit",
    "--min-duration",
    "--name",
    "--open",
]
TRACKED_SUBCOMMANDS = [
    "enhance",
    "analyze",
    "calibrate",
    "deploy",
    "doctor",
    "update",
    "web",
    "watch",
    "quick-action",
    "youtube-setup",
    "status",
    "wait",
    "init",
    "transcript",
    "completion",
]
SUBCOMMAND_DOCS = {
    "enhance": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
    "analyze": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
    "calibrate": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
    "deploy": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
    "doctor": ["README.md", "skills/reuse/SKILL.md"],
    "update": ["README.md", "skills/reuse/SKILL.md"],
    "web": ["README.md", "skills/reuse/SKILL.md"],
    "watch": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
    "quick-action": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
    "youtube-setup": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
    "status": ["README.md", "skills/reuse/SKILL.md"],
    "wait": ["README.md", "skills/reuse/SKILL.md"],
    "init": ["README.md", "skills/reuse/SKILL.md"],
    "transcript": ["README.md", "skills/reuse/SKILL.md"],
    "completion": ["README.md", "skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md"],
}
FORMAT_TOKENS = ("flac", "wav", "mp3", "m4a", "mp4", "ogg", "opus", "aac", "alac", "aiff")
CODECS = "wav|flac|mp3|m4a|mp4|opus|ogg"
ENDPOINTS = [
    "/batch",
    "/batch/{id}/upload",
    "/batch/{id}/start",
    "/batch/{id}/cancel",
    "/batch/{id}/ingest",
    "/youtube/status",
    "/youtube/setup",
    "/youtube/resolve",
    "/youtube/download",
    "/store",
    "/store/clear",
    "/jobs/{id}",
    "/results",
    "/results/{id}",
]
EXPECTED_JSON_FIELDS = [
    "done",
    "failed",
    "seconds",
    "gpu",
    "cost_usd",
    "audio_seconds",
    "gpu_seconds",
    "container_seconds",
    "throughput",
    "rtf",
    "gpu_only_seconds",
    "cpu_seconds",
    "rtf_gpu",
    "estimated_gpu_seconds",
    "estimate_ratio",
    "estimated_model_gpu_seconds",
    "estimated_cpu_seconds",
    "loudness_target",
    "true_peak_target",
    "input_lufs",
    "output_lufs",
    "input_tp_dbtp",
    "output_tp_dbtp",
    "loudness_files",
    "failed_files",
    "skipped",
    "retried",
    "containers",
    "distinct_containers",
    "deployed",
    "cancelled",
    "cancelled_files",
    "youtube",
    "error",
]
REQUIRED_CONSTANTS = [
    "RTF_48K",
    "STARTUP_S",
    "MONO_FACTOR",
    "AMP_FACTOR_NONE",
    "FIXED_FILE_S",
    "CPU_S_PER_AUDIO_S",
    "GB_PER_HOUR",
    "OUTPUT_WARN_GB",
]
STALE_PATTERNS = [
    (re.compile(r"\bno\s+mp4\b", re.I), "claims no mp4 support"),
    (re.compile(r"\bmp4\b[^.\n]{0,40}\b(?:not|isn't|is not)\s+(?:supported|available|allowed)\b", re.I),
     "claims mp4 is unsupported"),
    (re.compile(r"\bmp4\s+batches?\s+(?:are|is)\s+(?:refused|unsupported|not supported|not allowed)\b(?!\s+unless)", re.I),
     "claims mp4 batches are refused"),
    (re.compile(r"--out-ext[^.\n]{0,60}\b(?:no|without|lacks?|missing)\b[^.\n]{0,20}\bmp4\b", re.I),
     "claims --out-ext lacks mp4"),
    (re.compile(r"\bmp4\b[^.\n]{0,40}\b(?:removed|dropped)\b", re.I), "claims mp4 was removed"),
]


@dataclass
class Result:
    ok: bool
    check: str
    detail: str
    file: str | None = None
    line: int | None = None

    def render(self) -> str:
        if self.ok:
            return f"PASS {self.check}: {self.detail}"
        loc = self.file or "?"
        if self.line is not None:
            loc = f"{loc}:{self.line}"
        return f"FAIL {loc}: {self.check}: {self.detail}"


def read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def blocks(text: str) -> list[tuple[int, str]]:
    """Return (start_line, block_text) for markdown bullets, paragraphs, headings, table rows."""
    lines = text.splitlines()
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        start = i
        stripped = line.lstrip()
        if stripped.startswith("#") or stripped.startswith("|"):
            out.append((start + 1, line))
            i += 1
            continue
        buf = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if not nxt.strip():
                break
            nxt_stripped = nxt.lstrip()
            if nxt_stripped.startswith(("- ", "* ")) or re.match(r"^\s*\d+\.\s", nxt):
                break
            if nxt_stripped.startswith("#") or nxt_stripped.startswith("|"):
                break
            buf.append(nxt)
            i += 1
        out.append((start + 1, "\n".join(buf)))
    return out


def add_group(results: list[Result], check: str, failures: list[Result], pass_detail: str) -> None:
    if failures:
        results.extend(failures)
    else:
        results.append(Result(True, check, pass_detail))


def parse_cli(root: Path) -> tuple[dict[str, dict], int | None, int | None]:
    src = read(root, "cli.py")
    tree = ast.parse(src)
    enhance: dict[str, dict] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "main"):
            continue
        vars_: set[str] = set()
        for stmt in ast.walk(node):
            if not (isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)):
                continue
            func = stmt.value.func
            if not (isinstance(func, ast.Attribute) and func.attr == "add_parser" and stmt.value.args):
                continue
            first = stmt.value.args[0]
            if isinstance(first, ast.Constant) and first.value == "enhance":
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        vars_.add(target.id)
        for stmt in ast.walk(node):
            if not (isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute)
                    and stmt.func.attr == "add_argument"):
                continue
            if not (isinstance(stmt.func.value, ast.Name) and stmt.func.value.id in vars_):
                continue
            opts = [a.value for a in stmt.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            flag = next((o for o in opts if o.startswith("--")), None)
            if not flag:
                continue
            info: dict = {"line": stmt.lineno, "choices": None, "action": None, "help": None}
            for kw in stmt.keywords:
                if kw.arg in ("choices", "action", "help"):
                    try:
                        info[kw.arg] = ast.literal_eval(kw.value)
                    except Exception:
                        pass
            enhance[flag] = info
    cap = None
    cap_line = None
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "min"
                and len(node.args) == 2):
            a, b = node.args
            if (isinstance(a, ast.Name) and a.id == "requested_parallel"
                    and isinstance(b, ast.Constant) and isinstance(b.value, int)):
                cap, cap_line = b.value, node.lineno
                break
    if cap is None:
        m = re.search(r"min\(requested_parallel,\s*(\d+)\)", src)
        if m:
            cap, cap_line = int(m.group(1)), line_of(src, m.start())
    return enhance, cap, cap_line


def parse_subcommands(root: Path) -> list[str]:
    src = read(root, "cli.py")
    tree = ast.parse(src)
    names: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "main"):
            continue
        for stmt in ast.walk(node):
            if not (isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute)
                    and stmt.func.attr == "add_parser" and stmt.args):
                continue
            first = stmt.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                names.append(first.value)
    return list(dict.fromkeys(names))


def parse_summary_fields(root: Path) -> tuple[list[str], int | None]:
    src = read(root, "cli.py")
    tree = ast.parse(src)
    base: list[str] = []
    summary_line = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_summary_json":
            summary_line = node.lineno
            for stmt in ast.walk(node):
                if (isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict)
                        and any(isinstance(t, ast.Name) and t.id == "payload" for t in stmt.targets)):
                    for key in stmt.value.keys:
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            base.append(key.value)
    extra: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_summary_json"):
            continue
        for kw in node.keywords:
            if kw.arg:
                extra.append(kw.arg)
            else:
                for sub in ast.walk(kw.value):
                    if isinstance(sub, ast.Dict):
                        for key in sub.keys:
                            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                                extra.append(key.value)
    return list(dict.fromkeys(base + extra)), summary_line


def parse_batch_cost(root: Path) -> dict[str, object]:
    tree = ast.parse(read(root, "batch_cost.py"))
    consts: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        consts[target.id] = ast.literal_eval(node.value)
                    except Exception:
                        pass
    return consts


def check_cli_flags(root: Path, docs: dict[str, str], results: list[Result]) -> None:
    enhance, _, _ = parse_cli(root)
    failures: list[Result] = []
    for flag in TRACKED_FLAGS:
        if flag not in enhance:
            failures.append(Result(False, "cli flags", f"enhance parser has no {flag}", "cli.py"))
    for doc in DOCS:
        text = docs[doc]
        for flag in TRACKED_FLAGS:
            pat = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(flag) + r"(?![A-Za-z0-9_-])")
            m = pat.search(text)
            if m and flag not in enhance:
                failures.append(Result(False, "cli flags", f"mentions removed flag {flag}",
                                       doc, line_of(text, m.start())))
            elif doc in FLAG_DOCS and not m:
                failures.append(Result(False, "cli flags", f"missing flag {flag}", doc))
    add_group(results, "cli flags", failures,
              f"cli.py defines all {len(TRACKED_FLAGS)} tracked flags; "
              f"{', '.join(FLAG_DOCS)} mention them")


def check_subcommands(root: Path, docs: dict[str, str], results: list[Result]) -> None:
    code = set(parse_subcommands(root))
    failures: list[Result] = []
    for sub in TRACKED_SUBCOMMANDS:
        if sub not in code:
            failures.append(Result(False, "cli subcommands", f"cli.py has no subcommand {sub}",
                                   "cli.py"))
    for doc in DOCS:
        text = docs[doc]
        for sub in TRACKED_SUBCOMMANDS:
            pat = re.compile(r"\breuse\s+" + re.escape(sub) + r"(?![A-Za-z0-9_-])")
            m = pat.search(text)
            if m and sub not in code:
                failures.append(Result(False, "cli subcommands",
                                       f"mentions removed subcommand {sub}",
                                       doc, line_of(text, m.start())))
            elif doc in SUBCOMMAND_DOCS.get(sub, []) and not m:
                failures.append(Result(False, "cli subcommands", f"missing subcommand {sub}", doc))
    add_group(results, "cli subcommands", failures,
              f"cli.py defines all {len(TRACKED_SUBCOMMANDS)} tracked subcommands; "
              f"{', '.join(FLAG_DOCS)} mention them")


def out_ext_contexts(text: str):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "--out-ext" in line:
            start = max(0, i - 2)
            end = min(len(lines), i + 3)
            yield i + 1, "\n".join(lines[start:end])


def format_tokens(ctx: str) -> set[str]:
    return {m.lower() for m in re.findall(r"\b(" + "|".join(FORMAT_TOKENS) + r")\b", ctx, re.I)}


def check_cli_choices(root: Path, docs: dict[str, str], results: list[Result]) -> None:
    enhance, _, _ = parse_cli(root)
    info = enhance.get("--out-ext")
    failures: list[Result] = []
    if not info or not info.get("choices"):
        failures.append(Result(False, "cli choices", "--out-ext has no choices in cli.py", "cli.py",
                               info["line"] if info else None))
        add_group(results, "cli choices", failures, "")
        return
    choices = [str(c).lower() for c in info["choices"]]
    for doc in DOCS:
        text = docs[doc]
        contexts = list(out_ext_contexts(text))
        if not contexts:
            if doc in FLAG_DOCS:
                failures.append(Result(False, "cli choices", "no --out-ext mention", doc))
            continue
        first_line = contexts[0][0]
        union: set[str] = set()
        full = False
        for line, ctx in contexts:
            toks = format_tokens(ctx)
            union |= toks
            if all(c in toks for c in choices):
                full = True
            for tok in sorted(toks):
                if tok not in choices:
                    failures.append(Result(False, "cli choices",
                                           f"--out-ext mentions '{tok}', not in code choices {choices}",
                                           doc, line))
        if doc in FLAG_DOCS:
            for choice in choices:
                if choice not in union:
                    failures.append(Result(False, "cli choices",
                                           f"--out-ext missing choice '{choice}'", doc, first_line))
            if not full:
                failures.append(Result(False, "cli choices",
                                       f"no --out-ext context lists all choices {choices}", doc, first_line))
    add_group(results, "cli choices", failures,
              f"--out-ext choices {choices} documented in {', '.join(FLAG_DOCS)}")


def check_parallel_cap(root: Path, docs: dict[str, str], results: list[Result]) -> None:
    _, cap, cap_line = parse_cli(root)
    failures: list[Result] = []
    if cap is None:
        failures.append(Result(False, "cli parallel cap",
                               "could not find min(requested_parallel, N) in cli.py", "cli.py"))
        add_group(results, "cli parallel cap", failures, "")
        return
    for doc in DOCS:
        text = docs[doc]
        claims: list[tuple[int, int, str]] = []
        for start, block in blocks(text):
            if not re.search(r"parallel|concurrent GPUs|max_containers|containers", block, re.I):
                continue
            for m in re.finditer(r"(?:cap|capped at|max)\s+(\d+)", block, re.I):
                claims.append((int(m.group(1)), start + block.count("\n", 0, m.start()), m.group(0)))
        if doc in FLAG_DOCS and not claims:
            failures.append(Result(False, "cli parallel cap", f"no documented cap (code caps at {cap})", doc))
        for value, line, text_match in claims:
            if value != cap:
                failures.append(Result(False, "cli parallel cap",
                                       f"documented '{text_match}', code caps at {cap}", doc, line))
    add_group(results, "cli parallel cap", failures,
              f"cap {cap} documented in {', '.join(DOCS)}")


def check_rtf(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    code = consts.get("RTF_48K")
    failures: list[Result] = []
    if not isinstance(code, dict) or not code:
        failures.append(Result(False, "batch_cost RTF_48K", "constant missing or not a dict", "batch_cost.py"))
        add_group(results, "batch_cost RTF_48K", failures, "")
        return
    code = {int(k): float(v) for k, v in code.items()}
    for doc in DOCS:
        text = docs[doc]
        pairs: list[tuple[int, float, int, str]] = []
        first_line = None
        for start, block in blocks(text):
            if not re.search(r"RTF|GPU seconds per stereo audio-second|batch_cost", block):
                continue
            if first_line is None:
                first_line = start
            for m in re.finditer(r"(\d{5})\s*:\s*([0-9]+(?:\.[0-9]+)?)", block):
                rate = int(m.group(1))
                if rate in code:
                    pairs.append((rate, float(m.group(2)), start + block.count("\n", 0, m.start()), m.group(0)))
            for m in re.finditer(r"(48|32|24|16)\s*kHz[\s:*`]*(?:(?:is|RTF)[\s:*`]*)?(0\.\d+)(?![\dx])",
                                 block, re.I):
                pairs.append((int(m.group(1)) * 1000, float(m.group(2)),
                              start + block.count("\n", 0, m.start()), m.group(0)))
            for m in re.finditer(r"(?<!\$)(0\.\d+)\s+at\s+(48|32|24|16)\s*kHz", block, re.I):
                pairs.append((int(m.group(2)) * 1000, float(m.group(1)),
                              start + block.count("\n", 0, m.start()), m.group(0)))
        seen: set[int] = set()
        for rate, value, line, text_match in pairs:
            seen.add(rate)
            expected = code.get(rate)
            if expected is None:
                failures.append(Result(False, "batch_cost RTF_48K",
                                       f"documented rate {rate} not in code {code}", doc, line))
                continue
            allowed = {expected}
            if rate == 48000:
                allowed |= {0.314, 0.317, 0.327}
            if not any(abs(value - a) < 1e-9 for a in allowed):
                failures.append(Result(False, "batch_cost RTF_48K",
                                       f"documented {rate} -> {value:g}, code has {expected:g}", doc, line))
        for rate, expected in code.items():
            if rate not in seen:
                failures.append(Result(False, "batch_cost RTF_48K",
                                       f"no documented value for {rate} (expected {expected:g})",
                                       doc, first_line))
    add_group(results, "batch_cost RTF_48K", failures,
              f"{code} matches {', '.join(DOCS)}")


def check_startup(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    expected = consts.get("STARTUP_S")
    failures: list[Result] = []
    if not isinstance(expected, (int, float)):
        failures.append(Result(False, "batch_cost STARTUP_S", "constant missing", "batch_cost.py"))
        add_group(results, "batch_cost STARTUP_S", failures, "")
        return
    expected = float(expected)
    patterns = [
        re.compile(r"STARTUP_S\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
        re.compile(r"startup is ([0-9]+(?:\.[0-9]+)?)\s*s", re.I),
        re.compile(r"startup \(?([0-9]+(?:\.[0-9]+)?)\s*s per container", re.I),
        re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*s of container startup", re.I),
        re.compile(r"STARTUP_S[^.]{0,30}?([0-9]+(?:\.[0-9]+)?)\s*s", re.I),
    ]
    for doc in DOCS:
        text = docs[doc]
        claims: list[tuple[float, int, str]] = []
        for pat in patterns:
            for m in pat.finditer(text):
                claims.append((float(m.group(1)), line_of(text, m.start()), m.group(0)))
        if not claims:
            failures.append(Result(False, "batch_cost STARTUP_S",
                                   f"no documented {expected:g} s startup claim", doc))
        for value, line, text_match in claims:
            if abs(value - expected) > 1e-9:
                failures.append(Result(False, "batch_cost STARTUP_S",
                                       f"documented '{text_match}', code has {expected:g} s", doc, line))
    add_group(results, "batch_cost STARTUP_S", failures,
              f"{expected:g} s matches {', '.join(DOCS)}")


def check_mono(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    expected = consts.get("MONO_FACTOR")
    failures: list[Result] = []
    if not isinstance(expected, (int, float)):
        failures.append(Result(False, "batch_cost MONO_FACTOR", "constant missing", "batch_cost.py"))
        add_group(results, "batch_cost MONO_FACTOR", failures, "")
        return
    expected = float(expected)
    patterns = [
        re.compile(r"MONO_FACTOR\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
        re.compile(r"\bmono\b[^.]{0,80}?\b([0-9]+(?:\.[0-9]+)?)x\b", re.I),
    ]
    for doc in DOCS:
        text = docs[doc]
        claims: list[tuple[float, int, str]] = []
        for pat in patterns:
            for m in pat.finditer(text):
                claims.append((float(m.group(1)), line_of(text, m.start()), m.group(0)))
        if not claims:
            failures.append(Result(False, "batch_cost MONO_FACTOR",
                                   f"no documented {expected:g}x mono claim", doc))
        for value, line, text_match in claims:
            if abs(value - expected) > 1e-9:
                failures.append(Result(False, "batch_cost MONO_FACTOR",
                                       f"documented '{text_match}', code has {expected:g}x", doc, line))
    add_group(results, "batch_cost MONO_FACTOR", failures,
              f"{expected:g}x matches {', '.join(DOCS)}")


def check_amp(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    expected = consts.get("AMP_FACTOR_NONE")
    failures: list[Result] = []
    if not isinstance(expected, (int, float)):
        failures.append(Result(False, "batch_cost AMP_FACTOR_NONE", "constant missing", "batch_cost.py"))
        add_group(results, "batch_cost AMP_FACTOR_NONE", failures, "")
        return
    expected = float(expected)
    expected_pct = round((expected - 1.0) * 100)
    patterns = [
        re.compile(r"AMP_FACTOR_NONE\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
        re.compile(r"(?:--amp none|fp32|AMP_FACTOR_NONE)[^.]{0,120}?([0-9]+(?:\.[0-9]+)?)x", re.I),
        re.compile(r"(?:--amp none|fp32|AMP_FACTOR_NONE)[^.]{0,120}?~([0-9]+)\s*%", re.I),
    ]
    for doc in DOCS:
        text = docs[doc]
        claims: list[tuple[float, int, str, str]] = []
        for idx, pat in enumerate(patterns):
            for m in pat.finditer(text):
                value = float(m.group(1))
                kind = "pct" if idx == 2 else "factor"
                claims.append((value, line_of(text, m.start()), m.group(0), kind))
        if not claims:
            failures.append(Result(False, "batch_cost AMP_FACTOR_NONE",
                                   f"no documented {expected:g}x / {expected_pct} % amp claim", doc))
        for value, line, text_match, kind in claims:
            want = float(expected_pct) if kind == "pct" else expected
            if abs(value - want) > 1e-9:
                unit = "%" if kind == "pct" else "x"
                failures.append(Result(False, "batch_cost AMP_FACTOR_NONE",
                                       f"documented '{text_match}', code has {want:g}{unit}", doc, line))
    add_group(results, "batch_cost AMP_FACTOR_NONE", failures,
              f"{expected:g}x ({expected_pct} %) matches {', '.join(DOCS)}")


def check_fixed(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    expected = consts.get("FIXED_FILE_S")
    failures: list[Result] = []
    if not isinstance(expected, (int, float)):
        failures.append(Result(False, "batch_cost FIXED_FILE_S", "constant missing", "batch_cost.py"))
        add_group(results, "batch_cost FIXED_FILE_S", failures, "")
        return
    expected = float(expected)
    patterns = [
        re.compile(r"FIXED_FILE_S\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
        re.compile(r"per-file CPU \(?([0-9]+(?:\.[0-9]+)?)\s*s", re.I),
        re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*s fixed", re.I),
        re.compile(r"files \* ([0-9]+(?:\.[0-9]+)?)", re.I),
        re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*s \+ [0-9.]+\s*ms", re.I),
    ]
    for doc in DOCS:
        text = docs[doc]
        claims: list[tuple[float, int, str]] = []
        for pat in patterns:
            for m in pat.finditer(text):
                claims.append((float(m.group(1)), line_of(text, m.start()), m.group(0)))
        if not claims:
            failures.append(Result(False, "batch_cost FIXED_FILE_S",
                                   f"no documented {expected:g} s per-file CPU claim", doc))
        for value, line, text_match in claims:
            if abs(value - expected) > 1e-9:
                failures.append(Result(False, "batch_cost FIXED_FILE_S",
                                       f"documented '{text_match}', code has {expected:g} s", doc, line))
    add_group(results, "batch_cost FIXED_FILE_S", failures,
              f"{expected:g} s matches {', '.join(DOCS)}")


def check_cpu(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    code = consts.get("CPU_S_PER_AUDIO_S")
    failures: list[Result] = []
    if not isinstance(code, dict) or not code:
        failures.append(Result(False, "batch_cost CPU_S_PER_AUDIO_S", "constant missing or not a dict",
                               "batch_cost.py"))
        add_group(results, "batch_cost CPU_S_PER_AUDIO_S", failures, "")
        return
    code = {str(k).lower(): float(v) for k, v in code.items()}
    full_docs = {"README.md", "skills/reuse-batch/SKILL.md", "docs/performance.md"}
    for doc in DOCS:
        text = docs[doc]
        pairs: list[tuple[str, float, int, str]] = []
        first_line = None
        for start, block in blocks(text):
            if not re.search(r"CPU_S_PER_AUDIO_S|Per-file CPU/encode", block):
                continue
            if first_line is None:
                first_line = start
            for m in re.finditer(rf"`?\b({CODECS})\b`?\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?\b", block, re.I):
                value = float(m.group(2))
                if (m.group(3) or "").lower() == "ms":
                    value /= 1000.0
                pairs.append((m.group(1).lower(), value,
                              start + block.count("\n", 0, m.start()), m.group(0)))
            for m in re.finditer(
                    rf"([0-9]+(?:\.[0-9]+)?)\s*(ms|s)`?\s+(?:per audio-second|/audio-s)[^.]{{0,30}}?\bfor\s+({CODECS})\b",
                    block, re.I):
                value = float(m.group(1))
                if m.group(2).lower() == "ms":
                    value /= 1000.0
                pairs.append((m.group(3).lower(), value,
                              start + block.count("\n", 0, m.start()), m.group(0)))
        seen: set[str] = set()
        for codec, value, line, text_match in pairs:
            seen.add(codec)
            expected = code.get(codec)
            if expected is None:
                failures.append(Result(False, "batch_cost CPU_S_PER_AUDIO_S",
                                       f"documented codec '{codec}' not in code {sorted(code)}", doc, line))
                continue
            if abs(value - expected) > 1e-9:
                failures.append(Result(False, "batch_cost CPU_S_PER_AUDIO_S",
                                       f"documented {codec} {value:g} s, code has {expected:g} s", doc, line))
        if doc in full_docs:
            for codec, expected in code.items():
                if codec not in seen:
                    failures.append(Result(False, "batch_cost CPU_S_PER_AUDIO_S",
                                           f"missing documented value for {codec} (expected {expected:g} s)",
                                           doc, first_line))
        else:
            flac = code.get("flac")
            if flac is not None and "flac" not in seen:
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*ms\s*(?:/audio-s|per audio-second)", text, re.I)
                if not m:
                    failures.append(Result(False, "batch_cost CPU_S_PER_AUDIO_S",
                                           f"no documented FLAC {flac * 1000:g} ms claim", doc))
                else:
                    value = float(m.group(1)) / 1000.0
                    if abs(value - flac) > 1e-9:
                        failures.append(Result(False, "batch_cost CPU_S_PER_AUDIO_S",
                                               f"documented FLAC {value * 1000:g} ms, code has {flac * 1000:g} ms",
                                               doc, line_of(text, m.start())))
    add_group(results, "batch_cost CPU_S_PER_AUDIO_S", failures,
              f"{len(code)} codecs match {', '.join(DOCS)}")


def check_gb(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    code = consts.get("GB_PER_HOUR")
    failures: list[Result] = []
    if not isinstance(code, dict) or not code:
        failures.append(Result(False, "batch_cost GB_PER_HOUR", "constant missing or not a dict",
                               "batch_cost.py"))
        add_group(results, "batch_cost GB_PER_HOUR", failures, "")
        return
    code = {str(k).lower(): float(v) for k, v in code.items()}
    full_docs = {"README.md", "skills/reuse-batch/SKILL.md", "docs/performance.md"}
    for doc in full_docs:
        text = docs[doc]
        pairs: list[tuple[str, float, int, str]] = []
        first_line = None
        for start, block in blocks(text):
            if not re.search(r"GB_PER_HOUR|Output size", block):
                continue
            if first_line is None:
                first_line = start
            for m in re.finditer(rf"`?\b({CODECS})\b`?\s+([0-9]+(?:\.[0-9]+)?)", block, re.I):
                pairs.append((m.group(1).lower(), float(m.group(2)),
                              start + block.count("\n", 0, m.start()), m.group(0)))
        seen: set[str] = set()
        for codec, value, line, text_match in pairs:
            seen.add(codec)
            expected = code.get(codec)
            if expected is None:
                failures.append(Result(False, "batch_cost GB_PER_HOUR",
                                       f"documented codec '{codec}' not in code {sorted(code)}", doc, line))
                continue
            if abs(value - expected) > 1e-9:
                failures.append(Result(False, "batch_cost GB_PER_HOUR",
                                       f"documented {codec} {value:g} GB/h, code has {expected:g} GB/h", doc, line))
        for codec, expected in code.items():
            if codec not in seen:
                failures.append(Result(False, "batch_cost GB_PER_HOUR",
                                       f"missing documented value for {codec} (expected {expected:g} GB/h)",
                                       doc, first_line))
    add_group(results, "batch_cost GB_PER_HOUR", failures,
              f"{len(code)} codecs match {', '.join(sorted(full_docs))}")


def check_warn(root: Path, docs: dict[str, str], consts: dict[str, object], results: list[Result]) -> None:
    expected = consts.get("OUTPUT_WARN_GB")
    failures: list[Result] = []
    if not isinstance(expected, (int, float)):
        failures.append(Result(False, "batch_cost OUTPUT_WARN_GB", "constant missing", "batch_cost.py"))
        add_group(results, "batch_cost OUTPUT_WARN_GB", failures, "")
        return
    expected = float(expected)
    required_docs = {"README.md", "skills/reuse-batch/SKILL.md", "docs/performance.md", "docs/engineering-log.md"}
    patterns = [
        re.compile(r"OUTPUT_WARN_GB\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
        re.compile(r"warning[^.]{0,60}?([0-9]+(?:\.[0-9]+)?)`?\s*GB", re.I),
        re.compile(r"([0-9]+(?:\.[0-9]+)?)`?\s*GB[^.]{0,30}?warning", re.I),
    ]
    for doc in DOCS:
        text = docs[doc]
        claims: list[tuple[float, int, str]] = []
        for pat in patterns:
            for m in pat.finditer(text):
                claims.append((float(m.group(1)), line_of(text, m.start()), m.group(0)))
        if doc in required_docs and not claims:
            failures.append(Result(False, "batch_cost OUTPUT_WARN_GB",
                                   f"no documented {expected:g} GB warning claim", doc))
        for value, line, text_match in claims:
            if abs(value - expected) > 1e-9:
                failures.append(Result(False, "batch_cost OUTPUT_WARN_GB",
                                       f"documented '{text_match}', code has {expected:g} GB", doc, line))
    add_group(results, "batch_cost OUTPUT_WARN_GB", failures,
              f"{expected:g} GB matches {', '.join(sorted(required_docs))}")


def check_json_fields(root: Path, docs: dict[str, str], results: list[Result]) -> None:
    fields, summary_line = parse_summary_fields(root)
    failures: list[Result] = []
    if not fields:
        failures.append(Result(False, "batch --json", "could not parse _summary_json fields", "cli.py",
                               summary_line))
        add_group(results, "batch --json", failures, "")
        return
    for field in EXPECTED_JSON_FIELDS:
        if field not in fields:
            failures.append(Result(False, "batch --json", f"_summary_json no longer emits '{field}'", "cli.py",
                                   summary_line))
    for doc in FLAG_DOCS:
        text = docs[doc]
        candidates: list[tuple[int, int, set[str]]] = []
        for start, block in blocks(text):
            if "out_dir" in block and "--json" in block:
                toks = set(re.findall(r"`([a-z][a-z0-9_]*)`", block))
                score = len(toks & set(fields))
                candidates.append((score, start, toks))
        if not candidates:
            failures.append(Result(False, "batch --json", "no summary field list found", doc))
            continue
        score, start, toks = max(candidates, key=lambda x: x[0])
        if score == 0:
            failures.append(Result(False, "batch --json", "no summary field list found", doc, start))
            continue
        for field in fields:
            if field not in toks:
                failures.append(Result(False, "batch --json", f"missing field '{field}'", doc, start))
        for tok in sorted(toks - set(fields)):
            failures.append(Result(False, "batch --json",
                                   f"mentions '{tok}', not emitted by _summary_json", doc, start))
    add_group(results, "batch --json", failures,
              f"all {len(fields)} fields documented in {', '.join(FLAG_DOCS)}")


def code_route_line(src: str, endpoint: str) -> int | None:
    checks = {
        "/batch": [r'path == "/batch"'],
        "/batch/{id}/upload": [r'path\.startswith\("/batch/"\)', r'action == "upload"'],
        "/batch/{id}/start": [r'path\.startswith\("/batch/"\)', r'action == "start"'],
        "/batch/{id}/cancel": [r'path\.startswith\("/batch/"\)',
                               r'parts\[2\] not in \("upload", "ingest", "start", "cancel"\)'],
        "/batch/{id}/ingest": [r'path\.startswith\("/batch/"\)', r'action == "ingest"'],
        "/youtube/status": [r'path == "/youtube/status"'],
        "/youtube/setup": [r'path == "/youtube/setup"'],
        "/youtube/resolve": [r'"/youtube/resolve"'],
        "/youtube/download": [r'"/youtube/download"'],
        "/store": [r'path == "/store"'],
        "/store/clear": [r'path == "/store/clear"'],
        "/jobs/{id}": [r'path\.startswith\("/jobs/"\)'],
        "/results": [r'path == "/results"'],
        "/results/{id}": [r'parts\[0\] == "results"'],
    }
    last = None
    for pat in checks[endpoint]:
        m = re.search(pat, src)
        if not m:
            return None
        last = m
    return line_of(src, last.start()) if last else None


def check_endpoints(root: Path, docs: dict[str, str], results: list[Result]) -> None:
    src = read(root, "web/dev_server.py")
    readme = docs["README.md"]
    failures: list[Result] = []
    for endpoint in ENDPOINTS:
        code_line = code_route_line(src, endpoint)
        if code_line is None:
            failures.append(Result(False, "web endpoints", f"missing route {endpoint}", "web/dev_server.py"))
        pat = re.escape(endpoint) + r"(?![A-Za-z0-9_/{])"
        if not re.search(pat, readme):
            failures.append(Result(False, "web endpoints", f"missing {endpoint}", "README.md"))
    add_group(results, "web endpoints", failures,
              f"all {len(ENDPOINTS)} routes in web/dev_server.py documented in README.md")


WEB_DOCS = [
    "README.md",
    "docs/web-console.md",
    "skills/reuse/SKILL.md",
]


def check_deployed_web(root: Path, results: list[Result]) -> None:
    failures: list[Result] = []
    src = read(root, "modal_app.py")
    for token in ("REUSE_WEB_TOKEN", "compare_digest", "run_web_batch", "yt_fetch", "RESULTS_ROOT"):
        if token not in src:
            failures.append(Result(False, "deployed web", f"modal_app.py missing {token}",
                                   "modal_app.py"))
    cli_src = read(root, "cli.py")
    for flag in ("--web", "--token"):
        if flag not in cli_src:
            failures.append(Result(False, "deployed web", f"cli.py missing {flag}", "cli.py"))
    for doc in WEB_DOCS:
        path = root / doc
        if not path.is_file():
            failures.append(Result(False, "deployed web", "missing doc", doc))
            continue
        text = path.read_text(encoding="utf-8")
        for needle in ("reuse deploy --web", "--token", "REUSE_WEB_TOKEN", "reuse deploy --stop"):
            if needle not in text:
                failures.append(Result(False, "deployed web", f"missing {needle}", doc))
    add_group(results, "deployed web", failures,
              f"token auth, batch/YouTube functions and deploy flags documented in "
              f"{', '.join(WEB_DOCS)}")


CONSOLE_OPS_TOKENS = [
    "REUSE_RESULT_TTL_HOURS",
    "REUSE_RATE_LIMIT_RPM",
    "REUSE_RATE_LIMIT_BURST",
    "REUSE_MAX_FILE_MB",
    "REUSE_MAX_TOTAL_MB",
    "REUSE_MAX_STORE_MB",
    "REUSE_CORS_ORIGINS",
    "REUSE_CALLBACK_TIMEOUT_S",
    "callback_url",
    "_cleanup_expired",
    "_deliver_callback",
]
MODAL_ONLY_OPS_TOKENS = [
    "REUSE_UPLOAD_TIMEOUT_S",
    "REUSE_REQUEST_TIMEOUT_S",
]
CONSOLE_OPS_DOCS = [
    "README.md",
    "docs/web-console.md",
    "skills/reuse/SKILL.md",
]
CONSOLE_OPS_REQUIRED = [
    "REUSE_RESULT_TTL_HOURS",
    "REUSE_RATE_LIMIT_RPM",
    "REUSE_MAX_FILE_MB",
    "REUSE_MAX_TOTAL_MB",
    "REUSE_CORS_ORIGINS",
    "callback_url",
    "/results",
]


def check_console_ops(root: Path, results: list[Result]) -> None:
    failures: list[Result] = []
    for rel in ("modal_app.py", "web/dev_server.py"):
        src = read(root, rel)
        for token in CONSOLE_OPS_TOKENS:
            if token not in src:
                failures.append(Result(False, "console ops", f"{rel} missing {token}", rel))
    modal_src = read(root, "modal_app.py")
    for token in MODAL_ONLY_OPS_TOKENS:
        if token not in modal_src:
            failures.append(Result(False, "console ops", f"modal_app.py missing {token}",
                                   "modal_app.py"))
    html = read(root, "web/index.html")
    for token in ("serverHistory", "refreshServerRuns", "/results"):
        if token not in html:
            failures.append(Result(False, "console ops", f"web/index.html missing {token}",
                                   "web/index.html"))
    for doc in CONSOLE_OPS_DOCS:
        text = read(root, doc)
        for token in CONSOLE_OPS_REQUIRED:
            if token not in text:
                failures.append(Result(False, "console ops", f"missing {token}", doc))
    batch_skill = read(root, "skills/reuse-batch/SKILL.md")
    for token in ("callback_url", "/results", "REUSE_RESULT_TTL_HOURS"):
        if token not in batch_skill:
            failures.append(Result(False, "console ops", f"missing {token}",
                                   "skills/reuse-batch/SKILL.md"))
    add_group(results, "console ops", failures,
              f"results library, TTL, rate limits, upload caps, CORS, timeouts and callbacks "
              f"documented in {', '.join(CONSOLE_OPS_DOCS)} + skills/reuse-batch/SKILL.md")


def check_stale(docs: dict[str, str], results: list[Result]) -> None:
    failures: list[Result] = []
    for doc in DOCS:
        text = docs[doc]
        for pat, label in STALE_PATTERNS:
            for m in pat.finditer(text):
                failures.append(Result(False, "stale claims",
                                       f"{label}: \"{m.group(0).strip()}\"", doc, line_of(text, m.start())))
    add_group(results, "stale claims", failures, f"no removed-feature claims in {len(DOCS)} docs")


def run_checks(root: Path) -> list[Result]:
    results: list[Result] = []
    missing = [rel for rel in ["cli.py", "batch_cost.py", "modal_app.py", "web/dev_server.py",
                               "docs/web-console.md", *DOCS] if not (root / rel).is_file()]
    if missing:
        return [Result(False, "files", f"missing {rel}", rel) for rel in missing]
    docs = {rel: read(root, rel) for rel in DOCS}
    consts = parse_batch_cost(root)
    for name in REQUIRED_CONSTANTS:
        if name not in consts:
            results.append(Result(False, f"batch_cost {name}", "constant missing", "batch_cost.py"))
    check_cli_flags(root, docs, results)
    check_subcommands(root, docs, results)
    check_cli_choices(root, docs, results)
    check_parallel_cap(root, docs, results)
    check_rtf(root, docs, consts, results)
    check_startup(root, docs, consts, results)
    check_mono(root, docs, consts, results)
    check_amp(root, docs, consts, results)
    check_fixed(root, docs, consts, results)
    check_cpu(root, docs, consts, results)
    check_gb(root, docs, consts, results)
    check_warn(root, docs, consts, results)
    check_json_fields(root, docs, results)
    check_endpoints(root, docs, results)
    check_deployed_web(root, results)
    check_console_ops(root, results)
    check_stale(docs, results)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root (default: this checkout)")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    results = run_checks(root)
    failures = [r for r in results if not r.ok]
    for result in results:
        print(result.render())
    if failures:
        print(f"\nFAILED: {len(failures)} mismatch(es)")
        return 1
    print(f"\nPASSED: {len(results)} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

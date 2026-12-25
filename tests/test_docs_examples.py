"""Regression tests for docs examples and packaging caveats.

These pin the docs-packaging audit fixes: documented eval manifests and
script commands must exist, markdown links must resolve, the 32 kHz cost
ratio must match batch_cost.py, youtube-setup docs must note the checkout
requirement, and the local/deployed YouTube API split must match modal_app.py.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _docs() -> list[Path]:
    files = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "blood/yt/README.md",
             *sorted((ROOT / "docs").glob("*.md")),
             *sorted((ROOT / "skills").rglob("*.md"))]
    return [p for p in files if p.is_file()]


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def test_documented_manifest_paths_exist() -> None:
    missing = []
    for path in _docs():
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"--manifest\s+([^\s\\`\"']+)", text):
            target = m.group(1).strip("`\"'")
            if target.startswith("scripts/") and not (ROOT / target).exists():
                missing.append(f"{_rel(path)}: {target}")
    assert not missing, "docs reference missing manifests:\n" + "\n".join(missing)


def test_documented_python_script_commands_exist() -> None:
    missing = []
    for path in _docs():
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"python3?\s+(scripts/[A-Za-z0-9_./-]+\.py)", text):
            if not (ROOT / m.group(1)).exists():
                missing.append(f"{_rel(path)}: {m.group(1)}")
    assert not missing, "docs run missing scripts:\n" + "\n".join(missing)


def test_markdown_relative_links_resolve() -> None:
    bad = []
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for path in _docs():
        text = path.read_text(encoding="utf-8")
        for m in link_re.finditer(text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = target.split("#", 1)[0]
            if not target:
                continue
            if not (path.parent / target).resolve().exists():
                bad.append(f"{_rel(path)}: {m.group(1)}")
    assert not bad, "broken relative markdown links:\n" + "\n".join(bad)


def test_eval_compare_docstring_uses_repo_suite_manifest() -> None:
    spec = importlib.util.spec_from_file_location("eval_compare_docs",
                                                  ROOT / "scripts" / "eval_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    doc = mod.__doc__ or ""
    assert "scripts/eval_suite.json" in doc
    assert "scripts/eval_real_manifest.json" not in doc
    assert (ROOT / "scripts" / "eval_suite.json").is_file()
    quality = (ROOT / "docs" / "quality-evaluation.md").read_text(encoding="utf-8")
    assert "--manifest scripts/eval_suite.json" in quality
    assert "--manifest scripts/eval_real_manifest.json" not in quality


def test_32khz_ratio_docs_match_cost_model() -> None:
    import batch_cost
    ratio = batch_cost.RTF_48K[32000] / batch_cost.RTF_48K[48000]
    assert round(ratio, 2) == 0.73
    for rel in ("skills/reuse/SKILL.md", "skills/reuse-batch/SKILL.md",
                "skills/reuse-batch/scripts/audit.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "0.71x" not in text, rel
        assert "0.73x" in text, rel


def test_youtube_setup_docs_note_checkout_requirement() -> None:
    for path in _docs():
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"reuse\s+youtube-setup", text):
            start = text.rfind("\n\n", 0, m.start()) + 2
            end = text.find("\n\n", m.end())
            block = text[start:end if end != -1 else len(text)]
            assert "checkout" in block.lower(), \
                f"{_rel(path)}: youtube-setup mention without checkout note"


def test_deployed_youtube_api_docs_match_modal_app() -> None:
    modal = (ROOT / "modal_app.py").read_text(encoding="utf-8")
    assert '"/youtube/setup"' not in modal
    start = modal.index('@api.get("/youtube/status")')
    end = modal.index("@api.post", start)
    status_block = modal[start:end]
    for field in ("available", "backend", "version", "hint", "mp4", "download_available"):
        assert field in status_block
    for field in ("setup_available", "setup_stage", "setup_error", "blood_available", "ready"):
        assert field not in status_block
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "local console only" in readme
    web_doc = (ROOT / "docs" / "web-console.md").read_text(encoding="utf-8")
    assert "no `POST /youtube/setup` route" in web_doc


def test_preview_decode_docs_match_console_limits() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "const DECODE_CAP = 96 * 1048576;" in html
    assert "const PREVIEW_RATES = [48000, 44100, 32000, 24000, 16000, 12000, 8000];" in html
    for rel in ("README.md", "docs/web-console.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "96 MB" in text, rel
        assert "8 kHz" in text, rel
        assert "recomputes when the audio metadata loads" in text, rel


def test_dry_run_json_settings_docs_match_code() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "when `--loudness` is on" not in readme
    assert "`settings.loudness`" in readme
    assert "`settings.true_peak`" in readme
    assert "`null` unless `--loudness` / `--true-peak` is set" in readme


def test_reus74_paragraph_marked_superseded() -> None:
    for rel in ("README.md", "docs/performance.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        start = text.index("**What changed (context-padded default, REUS-74")
        end = text.index("**What changed (balanced context edges, REUS-78", start)
        block = text[start:end]
        assert "superseded by REUS-78" in block, rel
        assert "0.682" in block, rel


def test_estimate_model_intro_matches_calibrated_constants() -> None:
    text = (ROOT / "docs" / "performance.md").read_text(encoding="utf-8")
    start = text.index("### Estimate model")
    end = text.index("### Calibration from real runs", start)
    block = text[start:end]
    assert "pre-kernel L40S (SM89) measurements with the stock" not in block
    assert "calibrated to the Dec 24-25" in block


def test_readme_repo_layout_lists_reuse_core() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start = readme.index("## Repo layout")
    assert "reuse_core/" in readme[start:]


def test_trust_existing_docs_match_noop_without_skip_existing() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "has no effect without `--skip-existing`" in readme

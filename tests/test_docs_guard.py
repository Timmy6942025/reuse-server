"""Tests for scripts/check_docs.py (docs drift guard)."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_docs.py"
FILES = [
    "cli.py",
    "batch_cost.py",
    "modal_app.py",
    "web/dev_server.py",
    "web/index.html",
    "README.md",
    "skills/reuse/SKILL.md",
    "skills/reuse-batch/SKILL.md",
    "docs/engineering-log.md",
    "docs/performance.md",
    "docs/web-console.md",
]


def run_checker(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)],
                          capture_output=True, text=True)


@pytest.fixture
def repo_copy(tmp_path: Path) -> Path:
    for rel in FILES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    return tmp_path


def replace_all(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not found in {path}"
    path.write_text(text.replace(old, new), encoding="utf-8")


def replace_ci(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(re.escape(old), new, text, flags=re.I)
    assert count, f"{old!r} not found in {path}"
    path.write_text(updated, encoding="utf-8")


def test_checker_passes_on_current_repo() -> None:
    proc = run_checker(ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout
    assert "FAIL" not in proc.stdout


@pytest.mark.parametrize("doc,flag", [
    ("README.md", "--trust-existing"),
    ("skills/reuse/SKILL.md", "--progress"),
    ("skills/reuse-batch/SKILL.md", "--preserve-tree"),
    ("README.md", "--deployed"),
    ("skills/reuse/SKILL.md", "--deployed"),
    ("skills/reuse-batch/SKILL.md", "--deployed"),
])
def test_missing_flag_fails(repo_copy: Path, doc: str, flag: str) -> None:
    replace_all(repo_copy / doc, flag, flag.lstrip("-"))
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert flag in proc.stdout
    assert doc in proc.stdout


@pytest.mark.parametrize("doc,sub", [
    ("README.md", "calibrate"),
    ("README.md", "deploy"),
    ("skills/reuse/SKILL.md", "deploy"),
    ("skills/reuse-batch/SKILL.md", "calibrate"),
])
def test_missing_subcommand_fails(repo_copy: Path, doc: str, sub: str) -> None:
    replace_all(repo_copy / doc, f"reuse {sub}", f"reuse {sub}x")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert sub in proc.stdout
    assert doc in proc.stdout


@pytest.mark.parametrize("doc,sub", [
    ("README.md", "watch"),
    ("skills/reuse/SKILL.md", "watch"),
    ("skills/reuse-batch/SKILL.md", "watch"),
    ("README.md", "quick-action"),
    ("skills/reuse/SKILL.md", "quick-action"),
    ("skills/reuse-batch/SKILL.md", "quick-action"),
])
def test_missing_mac_ergonomics_subcommand_fails(repo_copy: Path, doc: str, sub: str) -> None:
    replace_all(repo_copy / doc, f"reuse {sub}", f"reuse {sub}x")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert sub in proc.stdout
    assert doc in proc.stdout


@pytest.mark.parametrize("doc", [
    "README.md",
    "skills/reuse/SKILL.md",
    "skills/reuse-batch/SKILL.md",
])
def test_missing_out_ext_choice_fails(repo_copy: Path, doc: str) -> None:
    replace_ci(repo_copy / doc, "mp4", "ogg")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "mp4" in proc.stdout
    assert doc in proc.stdout


@pytest.mark.parametrize("doc,old,new,needle", [
    ("README.md", "48000: 0.096", "48000: 0.41", "RTF_48K"),
    ("skills/reuse-batch/SKILL.md", "STARTUP_S = 16", "STARTUP_S = 20", "STARTUP_S"),
    ("skills/reuse/SKILL.md", "0.5x", "0.7x", "MONO_FACTOR"),
    ("skills/reuse-batch/SKILL.md", "1.12x", "1.20x", "AMP_FACTOR_NONE"),
    ("docs/performance.md", "FIXED_FILE_S = 1.2", "FIXED_FILE_S = 2.0", "FIXED_FILE_S"),
    ("README.md", "mp3 0.010", "mp3 0.020", "CPU_S_PER_AUDIO_S"),
    ("docs/performance.md", "flac 0.38", "flac 0.48", "GB_PER_HOUR"),
    ("README.md", "OUTPUT_WARN_GB = 20", "OUTPUT_WARN_GB = 30", "OUTPUT_WARN_GB"),
    ("docs/engineering-log.md", "20 GB", "30 GB", "OUTPUT_WARN_GB"),
    ("skills/reuse/SKILL.md", "2.5 ms/audio-s for FLAC", "3.5 ms/audio-s for FLAC", "CPU_S_PER_AUDIO_S"),
])
def test_constant_mismatch_fails(repo_copy: Path, doc: str, old: str, new: str, needle: str) -> None:
    replace_all(repo_copy / doc, old, new)
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert needle in proc.stdout
    assert doc in proc.stdout
    assert re.search(re.escape(doc) + r":\d+", proc.stdout), proc.stdout


@pytest.mark.parametrize("doc", [
    "README.md",
    "skills/reuse/SKILL.md",
    "skills/reuse-batch/SKILL.md",
])
def test_missing_json_field_fails(repo_copy: Path, doc: str) -> None:
    replace_all(repo_copy / doc, "`cancelled_files`, ", "")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "cancelled_files" in proc.stdout
    assert doc in proc.stdout


@pytest.mark.parametrize("doc,field", [
    ("README.md", "estimated_gpu_seconds"),
    ("skills/reuse/SKILL.md", "estimate_ratio"),
    ("skills/reuse-batch/SKILL.md", "distinct_containers"),
    ("README.md", "deployed"),
])
def test_missing_new_json_field_fails(repo_copy: Path, doc: str, field: str) -> None:
    replace_all(repo_copy / doc, f"`{field}`", f"`{field}_x`")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert field in proc.stdout
    assert doc in proc.stdout


@pytest.mark.parametrize("endpoint", [
    "/store/clear",
    "/batch/{id}/ingest",
    "/youtube/status",
])
def test_missing_endpoint_fails(repo_copy: Path, endpoint: str) -> None:
    replace_all(repo_copy / "README.md", endpoint, "")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert endpoint in proc.stdout
    assert "README.md" in proc.stdout


def test_missing_deployed_web_doc_fails(repo_copy: Path) -> None:
    replace_all(repo_copy / "docs/web-console.md", "reuse deploy --web", "reuse deploy")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "deployed web" in proc.stdout
    assert "docs/web-console.md" in proc.stdout


def test_stale_claim_fails(repo_copy: Path) -> None:
    readme = repo_copy / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8")
                      + "\n\nMP4 batches are refused; no mp4 in batches.\n", encoding="utf-8")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "stale claims" in proc.stdout
    assert "README.md:" in proc.stdout
    assert "no mp4" in proc.stdout.lower()


def test_code_drift_cli_choice_fails(repo_copy: Path) -> None:
    replace_all(repo_copy / "cli.py",
                'choices=["flac", "wav", "mp3", "m4a", "mp4"]',
                'choices=["flac", "wav", "mp3", "m4a"]')
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "mp4" in proc.stdout
    assert "README.md" in proc.stdout


def test_code_drift_constant_fails(repo_copy: Path) -> None:
    replace_all(repo_copy / "batch_cost.py", "STARTUP_S = 16.0", "STARTUP_S = 20.0")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "STARTUP_S" in proc.stdout
    assert "README.md" in proc.stdout


def test_code_drift_endpoint_fails(repo_copy: Path) -> None:
    replace_all(repo_copy / "web/dev_server.py",
                'if path == "/store/clear":',
                'if path == "/store/clearX":')
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "/store/clear" in proc.stdout
    assert "web/dev_server.py" in proc.stdout


def test_code_drift_deployed_flag_fails(repo_copy: Path) -> None:
    replace_all(repo_copy / "cli.py", '"--deployed"', '"--deployedX"')
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "--deployed" in proc.stdout
    assert "cli.py" in proc.stdout


def test_code_drift_subcommand_fails(repo_copy: Path) -> None:
    replace_all(repo_copy / "cli.py", 'add_parser("calibrate"', 'add_parser("calibrateX"')
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "calibrate" in proc.stdout
    assert "cli.py" in proc.stdout


@pytest.mark.parametrize("sub", ["watch", "quick-action"])
def test_code_drift_mac_ergonomics_subcommand_fails(repo_copy: Path, sub: str) -> None:
    replace_all(repo_copy / "cli.py", f'add_parser("{sub}"', f'add_parser("{sub}X"')
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert sub in proc.stdout
    assert "cli.py" in proc.stdout


def test_code_drift_json_field_fails(repo_copy: Path) -> None:
    replace_all(repo_copy / "cli.py", '"distinct_containers": 0,',
                '"distinct_containersX": 0,')
    replace_all(repo_copy / "cli.py", "distinct_containers=distinct_containers,",
                "distinct_containersX=distinct_containers,")
    proc = run_checker(repo_copy)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "distinct_containers" in proc.stdout
    assert "cli.py" in proc.stdout


def test_ci_workflow_runs_guardrails() -> None:
    text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "guardrails:" in text
    assert "fetch-depth: 0" in text
    assert "python scripts/check_docs.py" in text
    assert "python scripts/check_attribution.py" in text
    assert "os: [ubuntu-latest, windows-latest]" in text
    assert "macos-latest" not in text


def test_readme_documents_ci_matrix_and_eval_gate() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "macOS is not in the CI matrix" in readme
    assert "Ubuntu and Windows" in readme
    assert "scripts/eval_quality.py" in readme

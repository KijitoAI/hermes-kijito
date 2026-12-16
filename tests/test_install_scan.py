"""`hermes plugins install` scans a community plugin and blocks it on a high-severity finding. The
plugin's own text (system-prompt lines included) must pass that scan. Skipped without Hermes."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

scan = pytest.importorskip("hermes_cli.plugins_install_scan")
guard = pytest.importorskip("tools.skills_guard")

REPO = Path(__file__).resolve().parents[1]


def test_install_scan_verdict_is_safe(tmp_path):
    src = tmp_path / "plugin-src"
    shutil.copytree(REPO, src, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"))
    result = scan.scan_plugin(src, source="community")
    high = [f for f in result.findings if f.severity in ("high", "critical")]
    assert result.verdict == "safe" and high == [], [(f.severity, f.file, f.line, f.pattern_id) for f in high]


def test_system_prompt_lines_raise_no_finding(plugin):
    provider = plugin.KijitoMemoryProvider()
    for text in (plugin.STATE_NOTE_LINE, provider.unavailable_reason()):
        assert guard._scan_text(f'X = "{text}"\n', "__init__.py", ".py", False) == [], text

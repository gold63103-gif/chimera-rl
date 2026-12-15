import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    assert match, "version не найден в pyproject.toml"
    return match.group(1)


def test_versions_are_consistent():
    import chimera
    import chimera_types

    expected = _pyproject_version()
    assert chimera.__version__ == expected
    assert chimera_types.__version__ == expected


def test_diagnostics_keys_and_format():
    from chimera.diagnostics import collect_diagnostics, format_diagnostics

    info = collect_diagnostics()
    for key in ("package", "version", "python", "numpy", "torch", "gymnasium", "cuda"):
        assert key in info
    assert "available" in info["cuda"]
    text = format_diagnostics(info)
    assert "Chimera" in text
    assert "python:" in text
    assert "cuda:" in text


def test_cli_version_flag():
    import chimera

    result = subprocess.run([sys.executable, "-m", "chimera.cli", "--version"],
                            cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0
    assert chimera.__version__ in result.stdout


def test_cli_doctor_flag():
    result = subprocess.run([sys.executable, "-m", "chimera.cli", "--doctor"],
                            cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0
    assert "Chimera" in result.stdout
    assert "torch:" in result.stdout

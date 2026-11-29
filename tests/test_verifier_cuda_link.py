import json
import subprocess
import sys
from pathlib import Path

import pytest

from sd_installer.installer import CUDA_LINK_WHEELS
from sd_installer.verifier import (
    VERIFICATION_CHECKS,
    cuda_link_check_code,
    expected_cuda_link_version,
)

ON_CP311_WINDOWS = sys.platform == "win32" and sys.version_info[:2] == (3, 11)
# A byte-for-byte copy of cuda-link's tests/fixtures/version_compat_vectors.json (ADR-0018).
VECTORS = json.loads((Path(__file__).parent / "fixtures" / "version_compat_vectors.json").read_text(encoding="utf-8"))


def test_expected_version_follows_the_wheel_url():
    assert expected_cuda_link_version() == "2.3.1"
    assert f"/v{expected_cuda_link_version()}/" in CUDA_LINK_WHEELS[(3, 11)]


def test_verifier_uses_the_compatible_version_check():
    name, code, description = next(c for c in VERIFICATION_CHECKS if c[0] == "cuda-link")
    assert code == cuda_link_check_code("2.3.1")
    assert "2.x >= 2.3.1" in description


def run_check(tmp_path, version, required="2.3.1"):
    pkg = tmp_path / "cuda_link"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    return subprocess.run([sys.executable, "-c", cuda_link_check_code(required)], cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(not ON_CP311_WINDOWS, reason="the check only runs on cp311 Windows")
def test_matching_version_passes(tmp_path):
    result = run_check(tmp_path, "2.3.1")
    assert result.returncode == 0 and result.stdout.strip() == "2.3.1"


@pytest.mark.skipif(not ON_CP311_WINDOWS, reason="the check only runs on cp311 Windows")
def test_newer_same_major_passes(tmp_path):
    """Another project already put a newer 2.x in this venv: the component runs on it."""
    result = run_check(tmp_path, "2.4.0")
    assert result.returncode == 0 and result.stdout.strip() == "2.4.0"


@pytest.mark.skipif(not ON_CP311_WINDOWS, reason="the check only runs on cp311 Windows")
def test_left_over_older_version_fails(tmp_path):
    result = run_check(tmp_path, "1.12.2")
    assert result.returncode != 0
    assert "cuda-link 1.12.2 installed, 2.x >= 2.3.1 required" in result.stderr


@pytest.mark.skipif(not ON_CP311_WINDOWS, reason="the check only runs on cp311 Windows")
def test_older_same_major_fails(tmp_path):
    result = run_check(tmp_path, "2.2.0")
    assert result.returncode != 0
    assert "cuda-link 2.2.0 installed, 2.x >= 2.3.1 required" in result.stderr


@pytest.mark.skipif(not ON_CP311_WINDOWS, reason="the check only runs on cp311 Windows")
def test_other_major_fails(tmp_path):
    result = run_check(tmp_path, "3.0.0")
    assert result.returncode != 0


@pytest.mark.skipif(not ON_CP311_WINDOWS, reason="the check only runs on cp311 Windows")
def test_non_string_version_fails_with_the_message(tmp_path):
    pkg = tmp_path / "cuda_link"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("__version__ = None\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", cuda_link_check_code("2.3.1")], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode != 0
    assert "cuda-link without a version installed, 2.x >= 2.3.1 required" in result.stderr
    assert "AttributeError" not in result.stderr


@pytest.mark.skipif(not ON_CP311_WINDOWS, reason="the check only runs on cp311 Windows")
@pytest.mark.parametrize("installed,required,expected", VECTORS["vectors"],
                         ids=[f"{i}-vs-{r}" for i, r, _ in VECTORS["vectors"]])
def test_check_matches_the_cuda_link_vectors(tmp_path, installed, required, expected):
    result = run_check(tmp_path, installed, required)
    assert (result.returncode == 0) is expected, result.stderr


@pytest.mark.skipif(ON_CP311_WINDOWS, reason="other platforms skip")
def test_other_platforms_skip(tmp_path):
    result = run_check(tmp_path, "0.0.0")
    assert result.returncode == 0 and result.stdout.startswith("SKIP")

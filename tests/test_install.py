"""The README's install command works on a clean copy of the repository."""
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_the_repo_builds_as_a_package(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    subprocess.run(f"git -C {REPO} archive HEAD | tar -x -C {src}", shell=True, check=True)
    # the working-tree pyproject, so the test sees uncommitted fixes
    (src / "pyproject.toml").write_text((REPO / "pyproject.toml").read_text())
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                    "-q", "-w", str(tmp_path / "w"), str(src)], check=True)
    names = zipfile.ZipFile(next((tmp_path / "w").glob("*.whl"))).namelist()
    assert "common/train.py" in names and "benchmark/train.py" in names
    assert "rsa/probes.py" in names and "rsa/natural_clips.json" in names

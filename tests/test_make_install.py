import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(
    os.name != "posix" or not shutil.which("make"), reason="needs POSIX make"
)
def test_make_install_from_clean_checkout(tmp_path, monkeypatch):
    # Exercise the real recipe offline with a dependency-free project.
    (tmp_path / "bin").mkdir()
    for tool in ("uv", "uvx"):
        path = shutil.which(tool)
        if path is None:
            pytest.skip(f"{tool} is not installed")
        (tmp_path / "bin" / tool).symlink_to(Path(path).absolute())

    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / ".venv"))
    find_python = ["uv", "python", "find", "3.12"]
    if subprocess.run(find_python, cwd=tmp_path).returncode:
        pytest.skip("The install target requires Python 3.12")

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "make-install-test"\nversion = "0.1.0"\n'
        'requires-python = ">=3.10"\n'
    )
    makefile = Path(__file__).resolve().parents[1] / "Makefile"
    install = ["make", "-f", str(makefile), "install"]
    subprocess.run(install, cwd=tmp_path, check=True)
    assert (tmp_path / "uv.lock").is_file()
    assert (tmp_path / ".venv" / "pyvenv.cfg").is_file()

    # The test target invokes install again, with the environment in place.
    subprocess.run(install, cwd=tmp_path, check=True)

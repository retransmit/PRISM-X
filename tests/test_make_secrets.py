"""deploy/make_secrets.py writes secrets the containers can read, on any host."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "make_secrets.py"


def _make(tmp_path: Path) -> Path:
    out = tmp_path / "secrets"
    subprocess.run([sys.executable, str(SCRIPT), "--dir", str(out)], check=True, capture_output=True)
    return out


def test_secret_files_end_in_a_unix_newline_on_every_host(tmp_path):
    out = _make(tmp_path)
    for path in out.glob("*.txt"):
        raw = path.read_bytes()
        assert raw.endswith(b"\n") and b"\r" not in raw, path.name


def test_the_database_url_carries_the_same_password(tmp_path):
    out = _make(tmp_path)
    password = (out / "postgres_password.txt").read_bytes().strip()
    assert f":{password.decode()}@db:5432/".encode() in (out / "database_url.txt").read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_files_are_readable_by_the_container_user_inside_a_private_directory(tmp_path):
    out = _make(tmp_path)
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    for path in out.glob("*.txt"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o644, path.name


def test_it_refuses_to_overwrite(tmp_path):
    _make(tmp_path)
    again = subprocess.run([sys.executable, str(SCRIPT), "--dir", str(tmp_path / "secrets")], capture_output=True)
    assert again.returncode != 0 and b"already holds" in again.stderr

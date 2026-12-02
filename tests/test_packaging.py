"""The package installs as a package: pip install -e . works and gives the commands."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def test_every_base_requirement_is_a_plain_requirement():
    lines = [
        line.split("#", 1)[0].strip()
        for line in (ROOT / "requirements-base.txt").read_text(encoding="utf-8").splitlines()
    ]
    requirements = [Requirement(line) for line in lines if line]
    assert any(r.name.lower() == "fastapi" for r in requirements)


def test_the_package_reads_its_dependencies_from_the_base_file():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["tool"]["setuptools"]["dynamic"]["dependencies"]["file"] == ["requirements-base.txt"]
    scripts = project["project"]["scripts"]
    assert {"prism-migrate", "prism-worker", "prism-serve"} <= set(scripts)


def test_the_full_install_adds_the_generator():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").split()
    assert "requirements-base.txt" in lines and "./generator" in lines


def test_serve_runs_uvicorn_with_the_configured_processes(monkeypatch):
    import uvicorn

    from prism import config
    from prism.api import serve

    seen: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(app=app, **kwargs))
    monkeypatch.setitem(config.load_config()["api"], "processes", 3)
    monkeypatch.setitem(config.load_config()["api"], "host", "0.0.0.0")
    serve.main()
    assert seen["app"] == "prism.api.main:app"
    assert seen["workers"] == 3 and seen["host"] == "0.0.0.0"
    assert seen["proxy_headers"] is True
    assert seen["log_config"]["formatters"], "uvicorn logs in Prism's format, JSON when logging.json is set"


def test_serve_sets_a_multiprocess_directory_for_several_processes(monkeypatch):
    import os

    import uvicorn

    from prism import config
    from prism.api import serve

    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    # Recorded first, so the variable serve() sets is removed again after the test.
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", "placeholder")
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR")
    monkeypatch.setitem(config.load_config()["api"], "processes", 1)
    serve.main()
    assert "PROMETHEUS_MULTIPROC_DIR" not in os.environ

    monkeypatch.setitem(config.load_config()["api"], "processes", 3)
    serve.main()
    directory = os.environ["PROMETHEUS_MULTIPROC_DIR"]
    assert os.path.isdir(directory) and os.listdir(directory) == []

def test_the_image_installs_the_generator_with_its_own_requirements():
    """The Indian track checks every request against the generator's contract, which imports
    the generator's dependencies (polars); an install without them answers 500."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "-e ./generator" in dockerfile
    assert "--no-deps -e ./generator" not in dockerfile


def test_serve_keeps_idle_connections_longer_than_a_client_would(monkeypatch):
    """A server that closes an idle connection just as a client reuses it drops that
    request (httpx and uvicorn both default to 5 s); the service keeps them longer."""
    import uvicorn

    from prism import config
    from prism.api import serve

    seen: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(app=app, **kwargs))
    serve.main()
    assert seen["timeout_keep_alive"] == int(config.get("api.keep_alive_seconds"))
    assert seen["timeout_keep_alive"] > 5

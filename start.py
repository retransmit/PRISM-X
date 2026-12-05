#!/usr/bin/env python3
"""One-click start: the service, the dashboard and the replay, together, on Windows, macOS or Linux.

Double-click ``start.bat`` (Windows) or ``start.command`` (macOS), or run ``./start.sh`` (Linux);
each runs this file. It uses the standard library only, so it can run before the project's
environment exists:

1. finds ``.venv`` (or creates it with Python 3.14 and installs the requirements), and the
   dashboard's ``node_modules`` (or runs ``npm ci``);
2. picks the track whose trained models and replay data are present (Indian first);
3. writes a local demo configuration under ``.prism-demo/`` (gitignored): a random token per
   role, kept between runs, the demo login on, and an audit log of its own;
4. starts the service, waits until it is ready, starts the dashboard and the replay, and opens
   the sign-in page in the browser;
5. stops everything it started on Ctrl+C, or when the service or the dashboard exits.

The demo login hands out tokens to anyone who can reach the service, so everything listens on
127.0.0.1 only. Logs are written to ``.prism-demo/logs/``.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROLES = ("scorer", "viewer", "analyst", "customer", "label_feed", "monitor")
API_PORT = 8000
DASHBOARD_PORT = 5173
WINDOWS = os.name == "nt"


def say(message: str) -> None:
    print(f"[prism] {message}", flush=True)


class StartError(Exception):
    """A reason the stack cannot start, stated for the person who double-clicked."""


# ---------------------------------------------------------------- environment

def venv_python(root: Path) -> Path:
    """The project environment's interpreter, where this platform puts it."""
    return root / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def _python_314() -> list[str] | None:
    """A Python 3.14 to build the environment with (the autoencoder needs PyTorch's 3.14 wheel)."""
    if sys.version_info[:2] == (3, 14):
        return [sys.executable]
    if WINDOWS and shutil.which("py"):
        probe = subprocess.run(["py", "-3.14", "-c", "print(1)"], capture_output=True, text=True)
        if probe.returncode == 0:
            return ["py", "-3.14"]
    found = shutil.which("python3.14")
    return [found] if found else None


def ensure_python(root: Path) -> Path:
    python = venv_python(root)
    if python.exists():
        check = subprocess.run([str(python), "-c", "import prism, uvicorn"], cwd=root, capture_output=True)
        if check.returncode == 0:
            return python
        say("The environment is missing packages; installing the requirements (several minutes).")
    else:
        base = _python_314()
        if base is None:
            raise StartError("Python 3.14 is needed to set up the project. Install it from python.org and run this again.")
        say("Creating the Python environment in .venv (first run only).")
        subprocess.run([*base, "-m", "venv", str(root / ".venv")], cwd=root, check=True)
        say("Installing the requirements (first run only; PyTorch makes this take several minutes).")
    subprocess.run([str(python), "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=root, check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-q", "-e", "."], cwd=root, check=True)
    return python


def ensure_node(root: Path) -> str:
    npm = shutil.which("npm")
    if npm is None:
        raise StartError("Node.js (with npm) is needed for the dashboard. Install it from nodejs.org and run this again.")
    if not (root / "frontend" / "node_modules").exists():
        say("Installing the dashboard's packages (first run only).")
        subprocess.run([npm, "ci"], cwd=root / "frontend", check=True)
    return npm


# ---------------------------------------------------------------- track and configuration

def track_ready(root: Path, track: str) -> bool:
    """Whether the track has a trained bundle and the data its replay reads."""
    manifest = root / "models" / track / "manifest.json"
    data = root / "data" / "raw" / ("india/demo_in.csv" if track == "india" else "creditcard.csv")
    return manifest.exists() and data.exists()


def choose_track(root: Path, wanted: str) -> str:
    if wanted != "auto":
        if not track_ready(root, wanted):
            raise StartError(
                f"The {wanted} track is not ready: it needs models/{wanted}/manifest.json and its replay data. "
                f"Train it with: python -m prism.training.train --track {wanted} --model all")
        return wanted
    for track in ("india", "ulb"):
        if track_ready(root, track):
            return track
    raise StartError(
        "No trained models were found. Put the data in data/raw/ (README, Setup) and train a track, for example: "
        "python -m prism.training.train --track india --model all")


def demo_tokens(state: Path) -> dict[str, str]:
    """One random token per role, kept between runs so a browser that signed in stays signed in."""
    path = state / "tokens.json"
    tokens = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    changed = False
    for role in ROLES:
        if not tokens.get(role):
            tokens[role] = secrets.token_urlsafe(32)
            changed = True
    if changed:
        state.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(tokens, indent=2), encoding="utf-8")
    return tokens


def fresh_audit_log(state: Path, track: str) -> None:
    """Start each run with an empty demo audit log, keeping the last run's as audit_<track>.prev.db.

    The replay sends the demo export's own transaction ids from the first row every time, and the
    service answers a repeated id from the log without writing a new row, so a log kept from an
    earlier run would leave the feed standing still until the replay passed the ids it already holds.
    """
    for suffix in ("", "-wal", "-shm", "-journal"):
        current = state / f"audit_{track}.db{suffix}"
        previous = state / f"audit_{track}.prev.db{suffix}"
        previous.unlink(missing_ok=True)
        if current.exists():
            current.replace(previous)


def write_overlay(state: Path, track: str, tokens: dict[str, str]) -> Path:
    """The local configuration the started processes read instead of config.local.yaml."""
    state.mkdir(parents=True, exist_ok=True)
    database = (state / f"audit_{track}.db").resolve().as_posix()
    lines = [
        "# Written by start.py for the local demo; do not use for a deployment.",
        f"track: {track}",
        "api:",
        f"  database_url: sqlite:///{database}",
        "  demo_login: true",
        "  credentials:",
        *(f"    {role}: {tokens[role]}" for role in ROLES),
    ]
    path = state / "config.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- processes

def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def spawn(command: list[str], cwd: Path, env: dict[str, str], log: Path) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    out = open(log, "w", encoding="utf-8")
    # On Windows the children stay in this console, so closing the window stops them too. On POSIX each
    # gets a session of its own, so it can be stopped with everything it started; closing the terminal
    # reaches this process as SIGHUP, which is turned into a clean stop below.
    extra = {} if WINDOWS else {"start_new_session": True}
    return subprocess.Popen(command, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, **extra)


def stop(process: subprocess.Popen) -> None:
    """Stop a process and everything it started (npm starts node; uvicorn may start children)."""
    if process.poll() is not None:
        return
    if WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def tail(log: Path, lines: int = 15) -> str:
    try:
        return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def wait_for_service(process: subprocess.Popen, log: Path, timeout: float = 240.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise StartError(f"The service stopped while starting. Last lines of {log}:\n{tail(log)}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{API_PORT}/api/v1/health", timeout=2) as answer:
                health = json.loads(answer.read())
            if health.get("status") == "ready":
                return
            if health.get("status") == "no_models":
                raise StartError(f"The service has no models: {health.get('detail')}")
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise StartError(f"The service did not become ready in {timeout:.0f} s. See {log}.")


def wait_for_port(process: subprocess.Popen, port: int, log: Path, what: str, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise StartError(f"The {what} stopped while starting. Last lines of {log}:\n{tail(log)}")
        if port_in_use(port):
            return
        time.sleep(0.5)
    raise StartError(f"The {what} did not start in {timeout:.0f} s. See {log}.")


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the PRISM-X service, dashboard and replay together.")
    parser.add_argument("--track", choices=("auto", "india", "ulb"), default="auto")
    parser.add_argument("--rate", type=float, default=1.5, help="seconds between replayed payments")
    parser.add_argument("--no-replay", action="store_true", help="start the service and the dashboard only")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)

    state = ROOT / ".prism-demo"
    logs = state / "logs"
    processes: list[subprocess.Popen] = []
    try:
        for port, what in ((API_PORT, "the service"), (DASHBOARD_PORT, "the dashboard")):
            if port_in_use(port):
                raise StartError(f"Port {port}, needed by {what}, is already in use. Stop whatever is running there first.")
        python = ensure_python(ROOT)
        npm = ensure_node(ROOT)
        track = choose_track(ROOT, args.track)
        tokens = demo_tokens(state)
        fresh_audit_log(state, track)
        overlay = write_overlay(state, track, tokens)
        env = {**os.environ, "PRISM_LOCAL_CONFIG": str(overlay), "PRISM_TRACK": track, "PYTHONUNBUFFERED": "1"}

        say(f"Starting the service on the {track} track (loading the models takes a moment).")
        api = spawn([str(python), "-m", "uvicorn", "prism.api.main:app", "--host", "127.0.0.1", "--port", str(API_PORT)],
                    ROOT, env, logs / "service.log")
        processes.append(api)
        wait_for_service(api, logs / "service.log")

        say("Starting the dashboard.")
        dashboard = spawn([npm, "run", "dev", "--", "--host", "127.0.0.1", "--port", str(DASHBOARD_PORT), "--strictPort"],
                          ROOT / "frontend", env, logs / "dashboard.log")
        processes.append(dashboard)
        wait_for_port(dashboard, DASHBOARD_PORT, logs / "dashboard.log", "dashboard")

        if not args.no_replay:
            say(f"Starting the replay: one payment every {args.rate:g} s.")
            processes.append(spawn([str(python), "simulator/stream.py", "--track", track, "--rate", str(args.rate)],
                                   ROOT, {**env, "PRISM_SCORER_TOKEN": tokens["scorer"]}, logs / "replay.log"))

        url = f"http://localhost:{DASHBOARD_PORT}/#login"
        if not args.no_browser:
            webbrowser.open(url)
        say(f"Running. Dashboard: {url}  (pick a demo persona to sign in)")
        say(f"Logs: {logs}. Press Ctrl+C, or close this window, to stop everything.")
        while True:
            for process, what in ((api, "service"), (dashboard, "dashboard")):
                if process.poll() is not None:
                    log = logs / ("service.log" if what == "service" else "dashboard.log")
                    raise StartError(f"The {what} stopped. Last lines of {log}:\n{tail(log)}")
            time.sleep(1)
    except KeyboardInterrupt:
        say("Stopping.")
        return 0
    except StartError as error:
        say(str(error))
        return 1
    except subprocess.CalledProcessError as error:
        say(f"Setup failed: {' '.join(map(str, error.cmd))} exited with {error.returncode}.")
        return 1
    finally:
        for process in reversed(processes):
            stop(process)


if __name__ == "__main__":
    sys.exit(main())

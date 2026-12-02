"""Nothing is lost when service and worker processes are killed mid-stream.

Real processes on a real audit log: several single-process services and workers are
started, Indian payments and analyst verdicts are sent at a fixed rate, and a killer
ends a random process every few seconds without warning (``Popen.kill``) and restarts
it. Afterwards every answered payment must have exactly one row, no row may be left
pending, every alert must carry its explanation, and every accepted verdict its label.

Deselected by default (marker ``durability``). Run with
``PRISM_TEST_POSTGRES_URL=... pytest tests/durability -m durability -s``.
"""

from __future__ import annotations

import json
import os
import random
import secrets
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest
import yaml
from sqlalchemy import create_engine, text

from prism import config

pytestmark = pytest.mark.durability

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Scenario:
    services: int
    workers: int
    rate: float  # payments a second, sent on schedule whatever the answers do
    seconds: float
    min_kills: int
    min_backlog_kills: int  # kills of a worker while rows were pending
    kill_gap: tuple[float, float] = (3.0, 7.0)
    restart_after: float = 1.0
    retry_for: float = 30.0
    drain_for: float = 120.0


POSTGRES = Scenario(services=3, workers=2, rate=40.0, seconds=90.0, min_kills=10, min_backlog_kills=3)
# SQLite runs one worker; this checks the harness itself on a machine with no Postgres.
SQLITE = Scenario(services=2, workers=1, rate=10.0, seconds=30.0, min_kills=3, min_backlog_kills=0)


def _needs_the_indian_deployment() -> Path:
    stem = config.get_path("tracks.india.demo_stem")
    if not Path(f"{stem}.csv").exists():
        pytest.skip(f"the Indian demo export is not at {stem}.csv")
    if not (ROOT / "models" / "india").is_dir():
        pytest.skip("models/india is not trained")
    return stem


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass
class Process:
    name: str
    command: list[str]
    env: dict[str, str]
    log: Path
    port: int | None = None
    handle: subprocess.Popen | None = None

    def start(self) -> None:
        stream = self.log.open("ab")
        self.handle = subprocess.Popen(self.command, cwd=ROOT, env=self.env, stdout=stream, stderr=subprocess.STDOUT)

    def kill(self) -> None:
        if self.handle is not None and self.handle.poll() is None:
            self.handle.kill()
            self.handle.wait()

    def alive(self) -> bool:
        return self.handle is not None and self.handle.poll() is None


@dataclass
class Tally:
    sent: int = 0
    answered: dict[str, bool] = field(default_factory=dict)  # id -> flagged
    unanswered: list[str] = field(default_factory=list)
    decided: list[str] = field(default_factory=list)
    kills: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _overlay(tmp: Path, url: str, analyst: str, scorer: str) -> Path:
    path = tmp / "overlay.yaml"
    path.write_text(yaml.safe_dump({
        "track": "india",
        "api": {
            "database_url": url,
            "migrate_on_start": False,
            "credentials": {"scorer": scorer, "analyst": analyst, "customer": secrets.token_urlsafe(24),
                            "label_feed": ""},
            "demo_login": False,
        },
        "worker": {"embedded": False, "poll_seconds": 0.05},
        "auth": {"mode": "static"},
        "live": {"enabled": False},
    }), encoding="utf-8")
    return path


def _fleet(tmp: Path, scenario: Scenario, overlay: Path) -> list[Process]:
    env = {
        **os.environ,
        "PRISM_LOCAL_CONFIG": str(overlay),
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONUNBUFFERED": "1",
    }
    for variable in config.ENV_OVERRIDES.values():
        env.pop(variable, None)
    fleet = []
    for index in range(scenario.services):
        port = _free_port()
        fleet.append(Process(
            f"service-{index}",
            [sys.executable, "-m", "uvicorn", "prism.api.main:app", "--host", "127.0.0.1", "--port", str(port),
             "--log-level", "warning"],
            env, tmp / f"service-{index}.log", port=port,
        ))
    for index in range(scenario.workers):
        fleet.append(Process(f"worker-{index}", [sys.executable, "-m", "prism.worker"], env, tmp / f"worker-{index}.log"))
    return fleet


def _wait_ready(service: Process, deadline: float) -> None:
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{service.port}/api/v1/health", timeout=2.0).json().get("status") == "ready":
                return
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"{service.name} did not become ready; see {service.log}")


def _post_until_accepted(services: list[Process], start: int, path: str, body: dict, headers: dict,
                         accept: int, retry_for: float) -> httpx.Response | None:
    """POST to the services in turn until one accepts, or give up after ``retry_for``."""
    deadline = time.monotonic() + retry_for
    turn = start
    while time.monotonic() < deadline:
        service = services[turn % len(services)]
        turn += 1
        try:
            response = httpx.post(f"http://127.0.0.1:{service.port}{path}", json=body, headers=headers, timeout=10.0)
        except httpx.HTTPError:
            time.sleep(0.05)
            continue
        if response.status_code == accept:
            return response
        if response.status_code < 500:
            raise AssertionError(f"{path} answered {response.status_code}: {response.text}")
        time.sleep(0.05)
    return None


def _pending(url: str) -> int:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return int(conn.execute(text("SELECT COUNT(*) FROM transaction_log WHERE completion = 'pending'")).scalar())
    finally:
        engine.dispose()


def run_scenario(url: str, scenario: Scenario, tmp: Path) -> dict:
    from prism.live.run import india_payload
    from prism.data.india import load_india

    stem = _needs_the_indian_deployment()
    subprocess.run([sys.executable, "-m", "prism.api.migrate", "--database-url", url], cwd=ROOT, check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    analyst = secrets.token_urlsafe(24)
    scorer = secrets.token_urlsafe(24)
    fleet = _fleet(tmp, scenario, _overlay(tmp, url, analyst, scorer))
    services = [p for p in fleet if p.port is not None]
    rows = load_india(stem).head(int(scenario.rate * scenario.seconds))
    run_token = secrets.token_hex(3)
    seed = random.SystemRandom().randrange(2**32)
    print(f"[kill] seed {seed}, logs in {tmp}")
    tally = Tally()
    stop = threading.Event()

    def send(index: int, row) -> None:
        payload = india_payload(row)
        payload["transaction_id"] = f"kill-{run_token}-{index}"
        answer = _post_until_accepted(services, index, "/api/v1/predict", payload,
                                      {"Authorization": f"Bearer {scorer}"}, 200, scenario.retry_for)
        with tally.lock:
            if answer is None:
                tally.unanswered.append(payload["transaction_id"])
                return
            tally.answered[payload["transaction_id"]] = bool(answer.json()["flagged"])
        if answer.json()["flagged"]:
            verdict = {"transaction_id": payload["transaction_id"], "verdict": "fraud"}
            accepted = _post_until_accepted(services, index + 1, "/api/v1/decisions", verdict,
                                            {"Authorization": f"Bearer {analyst}"}, 201, scenario.retry_for)
            if accepted is not None:
                with tally.lock:
                    tally.decided.append(payload["transaction_id"])

    def killer() -> None:
        chance = random.Random(seed)
        while not stop.wait(chance.uniform(*scenario.kill_gap)):
            victim = chance.choice(fleet)
            backlog = _pending(url)
            victim.kill()
            tally.kills.append({"process": victim.name, "pending_at_kill": backlog, "at": time.monotonic()})
            time.sleep(scenario.restart_after)
            victim.start()

    try:
        for process in fleet:
            process.start()
        ready_by = time.monotonic() + 180.0
        for service in services:
            _wait_ready(service, ready_by)

        kill_thread = threading.Thread(target=killer, daemon=True)
        kill_thread.start()
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=32) as pool:
            for index, (_, row) in enumerate(rows.iterrows()):
                due = started + index / scenario.rate
                time.sleep(max(0.0, due - time.monotonic()))
                pool.submit(send, index, row)
                tally.sent += 1
        stop.set()
        kill_thread.join()

        for process in fleet:
            if not process.alive():
                process.start()
        deadline = time.monotonic() + scenario.drain_for
        while _pending(url) > 0 and time.monotonic() < deadline:
            time.sleep(0.5)
    finally:
        stop.set()
        for process in fleet:
            process.kill()

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            stored = {r[0]: r for r in conn.execute(text(
                "SELECT transaction_id, flagged, completion, explanation_json, completion_error FROM transaction_log"
            ))}
            labelled = {r[0] for r in conn.execute(text("SELECT transaction_id FROM label WHERE source = 'analyst'"))}
            decisions = {r[0] for r in conn.execute(text("SELECT transaction_id FROM decision"))}
    finally:
        engine.dispose()

    report = {
        "seed": seed,
        "sent": tally.sent,
        "answered": len(tally.answered),
        "unanswered": len(tally.unanswered),
        "decided": len(tally.decided),
        "kills": len(tally.kills),
        "worker_kills_with_backlog": sum(
            1 for k in tally.kills if k["process"].startswith("worker") and k["pending_at_kill"] > 0
        ),
        "pending": sum(1 for r in stored.values() if r[2] == "pending"),
        "failed": sum(1 for r in stored.values() if r[2] == "failed"),
        "rows": len(stored),
    }
    (tmp / "kill_report.json").write_text(json.dumps({**report, "kill_log": tally.kills}, indent=2), encoding="utf-8")
    print(f"[kill] {report}")

    missing = [i for i in tally.answered if i not in stored]
    assert not missing, f"{len(missing)} answered payments have no row, e.g. {missing[:5]}"
    assert report["pending"] == 0, "rows were left pending after the drain"
    unexplained = [i for i, r in stored.items() if r[1] and r[2] == "done" and not r[3]]
    assert not unexplained, f"{len(unexplained)} alerts finished without an explanation, e.g. {unexplained[:5]}"
    assert report["failed"] == 0, [r[4] for r in stored.values() if r[2] == "failed"][:5]
    assert all(i in labelled for i in tally.decided), "an accepted verdict lost its label"
    assert decisions <= labelled, "a stored verdict has no label"
    assert report["kills"] >= scenario.min_kills
    assert report["worker_kills_with_backlog"] >= scenario.min_backlog_kills
    return report


def test_nothing_is_lost_when_processes_are_killed(postgres_url, tmp_path):
    run_scenario(postgres_url, POSTGRES, tmp_path)


def test_the_harness_runs_on_sqlite_with_one_worker(tmp_path):
    run_scenario(f"sqlite:///{(tmp_path / 'kill.db').as_posix()}", SQLITE, tmp_path)

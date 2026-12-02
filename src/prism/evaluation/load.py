"""The load test: how much Prism carries on stated hardware, and that nothing is lost.

    python -m prism.evaluation.load --base http://localhost:8080 --secrets secrets \\
        --processes 4 --workers 3

Payments from the Indian demo export (fresh ids) go to /predict at a fixed arrival rate,
whatever the answers do: each answer's latency is measured from the moment its request
was due, so a service that falls behind shows its queueing instead of hiding it by
receiving fewer requests. The stages (``load`` in config.yaml):

- warm-up: ``load.warmup.rate`` a second for ``load.warmup.seconds``, reported and never
  judged, since a fresh process pays one-off costs on its first payments;
- sustained: ``load.sustained.rate`` a second for ``load.sustained.seconds``, judged on
  p99 against ``load.budget_ms`` with every request answered;
- burst: ``load.burst.rate`` a second for ``load.burst.seconds``, judged on nothing lost;
- ramp: from ``load.ramp.start`` up by ``load.ramp.step`` every ``load.ramp.step_seconds``
  until a step misses the budget or loses an answer; the knee is the last rate that held.

A fixed pool of senders carries the payments; a payment no sender is free for starts
late, and the wait counts in its latency. Each stage reports the latency from the due time,
the service's own time from the send, the send lag, and the answers completed a second.

After each stage the backlog is drained and checked: with ``--database-url-file``, by id
(every answered payment of the stage has its row in the audit log); without it, by count
(the log grew by at least the number answered). Either way nothing may be pending and
nothing more may have failed. Requests with no answer within the timeout are counted apart.
The result, with the hardware and the process counts, goes to
``reports/metrics/<track>/load.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import platform
import secrets
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import httpx
import numpy as np

from prism import config, tracks


@dataclass
class StageResult:
    name: str
    rate: float
    seconds: float
    sent: int = 0
    answered: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    # From each payment's due time: what a caller sending on schedule experiences,
    # including any wait for a free sender.
    latencies_ms: list[float] = field(default_factory=list)
    # From the moment the request left: the service's own time.
    service_ms: list[float] = field(default_factory=list)
    send_lag_ms: list[float] = field(default_factory=list)
    answered_ids: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def summary(self, budget_ms: float) -> dict[str, Any]:
        latencies = np.asarray(self.latencies_ms, dtype=float)

        service = np.asarray(self.service_ms, dtype=float)

        def percentile(q: float, values=latencies) -> float | None:
            return round(float(np.percentile(values, q)), 2) if values.size else None

        p99 = percentile(99)
        return {
            "name": self.name,
            "rate": self.rate,
            "seconds": self.seconds,
            "sent": self.sent,
            "answered": self.answered,
            "errors": dict(sorted(self.errors.items())),
            # Answers completed per second over the stage, tail included: what the service carried.
            "completed_per_second": round(self.answered / self.elapsed_seconds, 1) if self.elapsed_seconds else None,
            "service_p50_ms": percentile(50, service),
            "service_p99_ms": percentile(99, service),
            "p50_ms": percentile(50),
            "p95_ms": percentile(95),
            "p99_ms": p99,
            "max_ms": round(float(latencies.max()), 2) if latencies.size else None,
            # How late payments started against the schedule (busy senders); part of the latency.
            "send_lag_p99_ms": round(float(np.percentile(self.send_lag_ms, 99)), 2) if self.send_lag_ms else None,
            "within_budget": bool(p99 is not None and p99 <= budget_ms and self.answered == self.sent),
        }


async def run_stage(
    client: httpx.AsyncClient,
    payloads: Iterator[dict],
    *,
    name: str,
    rate: float,
    seconds: float,
    headers: dict[str, str],
    senders: int = 1000,
    phase: float = 0.0,
) -> StageResult:
    """Send ``rate`` payments a second for ``seconds`` on schedule. A fixed pool of senders
    takes the payments in order; each waits for its payment's due time, so the schedule
    never waits for an answer. When every sender is busy the next payment starts late:
    that lateness is recorded as send lag and is part of its latency, which always runs
    from the due time."""
    result = StageResult(name=name, rate=rate, seconds=seconds)
    loop = asyncio.get_running_loop()
    total = int(round(rate * seconds))
    start = loop.time() + 0.05 + phase
    claimed = 0

    async def sender() -> None:
        nonlocal claimed
        while claimed < total:
            index = claimed
            claimed += 1
            due = start + index / rate
            delay = due - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            sent_at = loop.time()
            result.send_lag_ms.append(max(0.0, sent_at - due) * 1000.0)
            payload = next(payloads)
            result.sent += 1
            try:
                response = await client.post("/api/v1/predict", json=payload, headers=headers)
                status = str(response.status_code)
            except httpx.HTTPError as exc:
                status = type(exc).__name__
            finished = loop.time()
            if status == "200":
                result.answered += 1
                result.latencies_ms.append((finished - due) * 1000.0)
                result.service_ms.append((finished - sent_at) * 1000.0)
                if "transaction_id" in payload:
                    result.answered_ids.append(str(payload["transaction_id"]))
            else:
                result.errors[status] = result.errors.get(status, 0) + 1

    await asyncio.gather(*(sender() for _ in range(max(1, min(senders, total)))))
    result.elapsed_seconds = loop.time() - start
    return result


async def _audit(client: httpx.AsyncClient, headers: dict[str, str]) -> dict[str, Any]:
    stats = (await client.get("/api/v1/stats", headers=headers)).json()
    return {"processed": int(stats["processed"]), **stats["completion"]}


def stage_prefix(run: str, stage: str) -> str:
    """The id prefix every payment of one stage carries, whichever share sent it."""
    return f"load-{run}-{stage}-"


async def settle(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    before: dict[str, Any],
    result: StageResult,
    timeout: float,
    stored_ids: Callable[[str], set[str]] | None = None,
    prefix: str = "",
) -> dict[str, Any]:
    """Wait for the worker to finish the stage's rows, then check nothing was lost. With the
    audit log at hand (``stored_ids``), by id: every answered payment of the stage has its
    row, and how many unanswered ones were recorded anyway. Without it, by count only."""
    started = time.monotonic()
    after = await _audit(client, headers)
    while after["pending"] > 0 and time.monotonic() - started < timeout:
        await asyncio.sleep(1.0)
        after = await _audit(client, headers)
    failed = after["failed"] - before["failed"]
    unanswered = result.sent - result.answered
    report: dict[str, Any] = {
        "answered": result.answered,
        "unanswered": unanswered,
        "pending_after_drain": after["pending"],
        "failed_rows": failed,
        "drain_seconds": round(time.monotonic() - started, 1),
    }
    if stored_ids is not None:
        stored = stored_ids(prefix)
        answered = set(result.answered_ids)
        missing = len(answered - stored)
        report.update({
            "check": "by id",
            "answered_missing": missing,
            "unanswered_recorded": len(stored - answered),
            "nothing_lost": bool(missing == 0 and after["pending"] == 0 and failed == 0),
        })
    else:
        growth = after["processed"] - before["processed"]
        report.update({
            "check": "by count",
            "audit_rows_added": growth,
            "nothing_lost": bool(growth >= result.answered and after["pending"] == 0 and failed == 0),
        })
    return report


def database_ids(url: str) -> Callable[[str], set[str]]:
    """Read the audit log's ids under a prefix, straight from the database."""
    from sqlalchemy import create_engine, text

    engine = create_engine(url)

    def read(prefix: str) -> set[str]:
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT transaction_id FROM transaction_log WHERE transaction_id LIKE :p"),
                                {"p": prefix + "%"})
            return {row[0] for row in rows}

    return read


def knee(steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The last ramp rate that held (within budget, nothing lost), and the first that did not."""
    held, broke = None, None
    for step in steps:
        if step["within_budget"] and step["settle"]["nothing_lost"]:
            held = step["rate"]
        else:
            broke = step["rate"]
            break
    return {"held": held, "first_failed": broke}


def cpu_model_from_cpuinfo(text: str) -> str | None:
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value.strip()
    return None


def hardware() -> dict[str, Any]:
    """What the run was measured on: the host and the Docker VM the stack ran in."""
    memory = None
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = status.ullTotalPhys
    elif Path("/proc/meminfo").exists():
        line = Path("/proc/meminfo").read_text().splitlines()[0]
        memory = int(line.split()[1]) * 1024
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = cpu_model_from_cpuinfo(Path("/proc/cpuinfo").read_text()) or cpu
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            cpu = out or cpu
    except (OSError, subprocess.SubprocessError):
        pass
    docker = None
    try:
        out = subprocess.run(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}} {{.OperatingSystem}}"],
                             capture_output=True, text=True, timeout=20).stdout.split(maxsplit=2)
        if len(out) == 3:
            docker = {"cpus": int(out[0]), "memory_bytes": int(out[1]), "os": out[2].strip()}
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    # Inside Docker Desktop on Windows (WSL2) the cores and memory seen here are the VM's.
    where = "a Docker Desktop VM (WSL2)" if "microsoft" in platform.platform().lower() else "the machine itself"
    return {
        "measured_in": where,
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "memory_bytes": memory,
        "os": platform.platform(),
        "docker_vm": docker,
    }


# The demo export as request templates, read once per process (it takes seconds).
_TEMPLATES: list[dict] = []


def _templates() -> list[dict]:
    if not _TEMPLATES:
        from prism.data.india import load_india
        from prism.live.run import india_payload

        rows = load_india(config.get_path("tracks.india.demo_stem"))
        _TEMPLATES.extend(india_payload(row) for _, row in rows.iterrows())
    return _TEMPLATES


def payload_source(prefix: str) -> Iterator[dict]:
    """Indian demo export rows as requests, cycled, each with an id under ``prefix``. The
    export is read here, before any clock starts, never on the first payment."""
    templates = _templates()

    def cycle() -> Iterator[dict]:
        index = 0
        while True:
            yield {**templates[index % len(templates)], "transaction_id": f"load-{prefix}-{index}"}
            index += 1

    return cycle()


def stage_payloads(run: str, stage: str, share: int) -> Iterator[dict]:
    """The payments of one share of one stage: ids unique to the run, the stage and the
    share, whichever process sends them (a repeated id is answered from the log, unscored)."""
    return payload_source(f"{run}-{stage}-{share}")


def merge(parts: Sequence[StageResult], *, name: str, rate: float, seconds: float) -> StageResult:
    """One stage's result from the parts its sender processes measured."""
    merged = StageResult(name=name, rate=rate, seconds=seconds)
    for part in parts:
        merged.sent += part.sent
        merged.answered += part.answered
        for status, count in part.errors.items():
            merged.errors[status] = merged.errors.get(status, 0) + count
        merged.latencies_ms.extend(part.latencies_ms)
        merged.service_ms.extend(part.service_ms)
        merged.answered_ids.extend(part.answered_ids)
        merged.send_lag_ms.extend(part.send_lag_ms)
        merged.elapsed_seconds = max(merged.elapsed_seconds, part.elapsed_seconds)
    return merged


def _stage_in_process(job: dict[str, Any]) -> StageResult:
    """One sender process's share of a stage: its own client and payments, starting at the
    shared wall-clock start, its schedule offset so the processes interleave."""
    source = stage_payloads(job["run"], job["name"], job["share"])

    async def go() -> StageResult:
        limits = httpx.Limits(max_connections=job["senders"], max_keepalive_connections=job["senders"])
        async with httpx.AsyncClient(base_url=job["base"], limits=limits, timeout=job["timeout"]) as client:
            wait = job["start_wall"] - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            return await run_stage(client, source, name=job["name"], rate=job["rate"], seconds=job["seconds"],
                                   headers=job["headers"], senders=job["senders"], phase=job["phase"])

    return asyncio.run(go())


async def run(
    base: str, scorer: str, viewer: str, settings: dict[str, Any], database_url: str | None = None
) -> dict[str, Any]:
    budget = float(settings["budget_ms"])
    as_scorer = {"Authorization": f"Bearer {scorer}"}
    as_viewer = {"Authorization": f"Bearer {viewer}"}
    token = secrets.token_hex(3)
    processes = int(settings["generator_processes"])
    pool = ProcessPoolExecutor(max_workers=processes)
    limits = httpx.Limits(max_connections=int(settings["senders"]),
                          max_keepalive_connections=int(settings["senders"]))
    timeout = float(settings["request_timeout_seconds"])
    drain = float(settings["drain_timeout_seconds"])
    stages: list[dict[str, Any]] = []
    async with httpx.AsyncClient(base_url=base, limits=limits, timeout=timeout) as client:
        health = (await client.get("/api/v1/health")).json()

        async def stage(name: str, rate: float, seconds: float) -> dict[str, Any]:
            before = await _audit(client, as_viewer)
            start_wall = time.time() + float(settings["prime_seconds"])
            jobs = [
                {"base": base, "run": token, "share": i, "name": name, "rate": rate / processes,
                 "seconds": seconds, "headers": as_scorer, "senders": max(1, int(settings["senders"]) // processes),
                 "timeout": timeout, "start_wall": start_wall, "phase": i / rate}
                for i in range(processes)
            ]
            loop = asyncio.get_running_loop()
            parts = await asyncio.gather(*(loop.run_in_executor(pool, _stage_in_process, job) for job in jobs))
            result = merge(parts, name=name, rate=rate, seconds=seconds)
            summary = result.summary(budget)
            summary["settle"] = await settle(
                client, as_viewer, before, result, drain,
                stored_ids=database_ids(database_url) if database_url else None, prefix=stage_prefix(token, name),
            )
            print(json.dumps({k: v for k, v in summary.items() if k != "errors"} | {"errors": summary["errors"]}))
            return summary

        warmup = await stage("warmup", float(settings["warmup"]["rate"]), float(settings["warmup"]["seconds"]))
        sustained = await stage("sustained", float(settings["sustained"]["rate"]), float(settings["sustained"]["seconds"]))
        burst = await stage("burst", float(settings["burst"]["rate"]), float(settings["burst"]["seconds"]))
        ramp = []
        rate = float(settings["ramp"]["start"])
        while rate <= float(settings["ramp"]["max"]):
            step = await stage(f"ramp-{int(rate)}", rate, float(settings["ramp"]["step_seconds"]))
            ramp.append(step)
            if not (step["within_budget"] and step["settle"]["nothing_lost"]):
                break
            rate += float(settings["ramp"]["step"])
        stages = [warmup, sustained, burst, *ramp]
    pool.shutdown()
    return {
        "track": health.get("track"),
        "models": health.get("models"),
        "budget_ms": budget,
        "request_timeout_seconds": timeout,
        "senders": int(settings["senders"]),
        "warmup": warmup,
        "sustained": sustained,
        "burst": burst,
        "ramp": ramp,
        "knee": knee(ramp),
        "verdict": {
            "sustained_within_budget": bool(sustained["within_budget"] and sustained["settle"]["nothing_lost"]),
            "burst_nothing_lost": bool(burst["settle"]["nothing_lost"]),
        },
        "stages_run": len(stages),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load test a running Prism stack.")
    parser.add_argument("--base", required=True, help="the dashboard's (or the service's) address")
    parser.add_argument("--secrets", required=True, help="the directory deploy/make_secrets.py wrote")
    parser.add_argument("--processes", type=int, required=True, help="service processes in the stack (recorded)")
    parser.add_argument("--workers", type=int, required=True, help="worker containers in the stack (recorded)")
    parser.add_argument("--out", default=None, help="where to write (default: reports/metrics/<track>/load.json)")
    parser.add_argument("--quick", action="store_true", help="a short run of every stage, to check the setup")
    parser.add_argument("--load-generator", default="the same host",
                        help="where the load was sent from (recorded)")
    parser.add_argument("--host", default=None, help="the machine under the stack, in words (recorded)")
    parser.add_argument("--database-url-file", default=None,
                        help="the audit log's URL (deploy/make_secrets.py's database_url), to check loss by id")
    args = parser.parse_args(argv)
    settings = dict(config.get("load"))
    if args.quick:
        settings = {**settings, **settings["quick"]}
    secret = Path(args.secrets)
    scorer = (secret / "scorer.txt").read_text(encoding="utf-8").strip()
    viewer = (secret / "viewer.txt").read_text(encoding="utf-8").strip()
    started = datetime.now(timezone.utc)
    database_url = Path(args.database_url_file).read_text(encoding="utf-8").strip() if args.database_url_file else None
    report = asyncio.run(run(args.base.rstrip("/"), scorer, viewer, settings, database_url))
    report.update({
        "started_at": started.isoformat(),
        "quick": args.quick,
        "hardware": {**hardware(), "host": args.host},
        "stack": {"service_processes": args.processes, "workers": args.workers,
                  "database": "postgres:17 in the compose stack", "load_generator": args.load_generator},
    })
    out = Path(args.out) if args.out else tracks.get(report["track"] or "india").metrics_dir / "load.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Written -> {out}")


if __name__ == "__main__":
    main()

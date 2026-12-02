"""The load driver: payments on schedule whatever the answers do, latency from the due
time, errors by status, loss checked after each stage, and the knee."""

from __future__ import annotations

import asyncio
import itertools

import httpx
from fastapi import FastAPI, Response

from prism.evaluation import load


def _app(delay: float = 0.0, fail_every: int = 0) -> FastAPI:
    app = FastAPI()
    seen = itertools.count()

    @app.post("/api/v1/predict")
    async def predict() -> Response:
        n = next(seen)
        await asyncio.sleep(delay)
        if fail_every and n % fail_every == 0:
            return Response(status_code=503)
        return Response(content='{"flagged": false}', media_type="application/json")

    return app


def _stage(app: FastAPI, rate: float, seconds: float) -> load.StageResult:
    async def go() -> load.StageResult:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payloads = ({"i": i} for i in itertools.count())
            return await load.run_stage(client, payloads, name="t", rate=rate, seconds=seconds, headers={})

    return asyncio.run(go())


def test_a_stage_sends_on_schedule_whatever_the_answers_do():
    result = _stage(_app(delay=0.3), rate=40, seconds=1.0)
    assert result.sent == 40 and result.answered == 40
    # Forty answers of 300 ms each, sent at 40 a second: on schedule, not one after another.
    assert result.elapsed_seconds < 2.0
    assert min(result.latencies_ms) >= 290, "latency runs from the due time and includes the wait"


def test_errors_are_counted_by_status_and_miss_the_budget():
    result = _stage(_app(fail_every=2), rate=40, seconds=0.5)
    summary = result.summary(budget_ms=100)
    assert summary["errors"] == {"503": 10} and summary["answered"] == 10
    assert summary["within_budget"] is False


def test_a_fast_stage_is_within_budget():
    summary = _stage(_app(), rate=50, seconds=0.5).summary(budget_ms=100)
    assert summary["within_budget"] is True and summary["p99_ms"] < 100


def _step(rate: float, ok: bool, lost: bool = False) -> dict:
    return {"rate": rate, "within_budget": ok, "settle": {"nothing_lost": not lost}}


def test_the_knee_is_the_last_rate_that_held():
    assert load.knee([_step(300, True), _step(400, True), _step(500, False)]) == {"held": 400, "first_failed": 500}
    assert load.knee([_step(300, False)]) == {"held": None, "first_failed": 300}
    assert load.knee([_step(300, True), _step(400, True, lost=True)]) == {"held": 300, "first_failed": 400}
    assert load.knee([_step(300, True)]) == {"held": 300, "first_failed": None}


def test_settle_finds_a_lost_answer():
    calls = iter([
        {"processed": 100, "completion": {"pending": 3, "done": 90, "failed": 0}},
        {"processed": 104, "completion": {"pending": 0, "done": 104, "failed": 0}},
    ])

    class Stats:
        async def get(self, path, headers=None):
            body = next(calls)
            return httpx.Response(200, json=body)

    async def go(answered: int) -> dict:
        before = {"processed": 95, "pending": 0, "failed": 0}
        result = load.StageResult(name="s", rate=1, seconds=1, sent=answered, answered=answered)
        return await load.settle(Stats(), {}, before, result, timeout=5)

    lost = asyncio.run(go(answered=10))  # 10 answered, only 9 rows added
    assert lost["nothing_lost"] is False and lost["audit_rows_added"] == 9


def test_the_cpu_model_is_read_from_cpuinfo():
    text = "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 7 7840HS w/ Radeon 780M Graphics\n"
    assert load.cpu_model_from_cpuinfo(text) == "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics"
    assert load.cpu_model_from_cpuinfo("nothing here") is None


def test_a_fixed_pool_of_senders_counts_its_own_queueing():
    """With every sender busy the next payment starts late; the delay is recorded as send
    lag and is part of that payment's latency, so it is never hidden."""

    async def go() -> load.StageResult:
        transport = httpx.ASGITransport(app=_app(delay=0.2))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payloads = ({"i": i} for i in itertools.count())
            return await load.run_stage(client, payloads, name="t", rate=40, seconds=1.0, headers={}, senders=5)

    result = asyncio.run(go())
    summary = result.summary(budget_ms=100)
    assert result.sent == 40 and result.answered == 40
    # Five senders at 200 ms each carry 25 a second: the last payments start well after they were due.
    assert summary["send_lag_p99_ms"] > 300
    assert max(result.latencies_ms) >= summary["send_lag_p99_ms"]


def test_the_payment_source_is_ready_before_the_clock_starts(monkeypatch):
    import time

    built = {"at": None}

    def slow_rows(stem):
        time.sleep(0.2)
        built["at"] = time.monotonic()
        import pandas as pd

        return pd.DataFrame({"x": [1, 2]})

    monkeypatch.setattr("prism.data.india.load_india", slow_rows)
    monkeypatch.setattr("prism.live.run.india_payload", lambda row: {"x": int(row["x"])})
    source = load.payload_source("tok")
    assert built["at"] is not None, "the export is read when the source is made, not on the first payment"
    first = next(source)
    assert first == {"x": 1, "transaction_id": "load-tok-0"}


def test_a_stage_split_across_processes_merges_their_results():
    parts = [
        load.StageResult(name="s", rate=10, seconds=1, sent=10, answered=9, errors={"503": 1},
                         latencies_ms=[10.0] * 9, send_lag_ms=[0.0] * 10, elapsed_seconds=1.1),
        load.StageResult(name="s", rate=10, seconds=1, sent=10, answered=10, errors={},
                         latencies_ms=[20.0] * 10, send_lag_ms=[1.0] * 10, elapsed_seconds=1.3),
    ]
    merged = load.merge(parts, name="s", rate=20, seconds=1)
    assert merged.sent == 20 and merged.answered == 19 and merged.errors == {"503": 1}
    assert len(merged.latencies_ms) == 19 and merged.elapsed_seconds == 1.3 and merged.rate == 20


def test_every_stage_and_share_sends_its_own_ids(monkeypatch):
    import pandas as pd

    monkeypatch.setattr("prism.data.india.load_india", lambda stem: pd.DataFrame({"x": [1, 2, 3]}))
    monkeypatch.setattr("prism.live.run.india_payload", lambda row: {"x": int(row["x"])})
    monkeypatch.setattr(load, "_TEMPLATES", [])
    seen: set[str] = set()
    for stage in ("warmup", "sustained"):
        for share in range(2):
            source = load.stage_payloads("run1", stage, share)
            for _ in range(5):
                seen.add(next(source)["transaction_id"])
    assert len(seen) == 20, "an id repeated across stages or shares is answered from the log, not scored"


def test_service_time_runs_from_the_send_and_queueing_shows_separately():
    async def go() -> load.StageResult:
        transport = httpx.ASGITransport(app=_app(delay=0.2))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payloads = ({"i": i, "transaction_id": f"t{i}"} for i in itertools.count())
            return await load.run_stage(client, payloads, name="t", rate=40, seconds=1.0, headers={}, senders=5)

    summary = asyncio.run(go()).summary(budget_ms=100)
    assert summary["service_p99_ms"] < 400, "the service's own time excludes the wait for a free sender"
    assert summary["p99_ms"] > summary["service_p99_ms"] + 300
    assert summary["completed_per_second"] < 40, "five senders at 200 ms complete about 25 a second"


def test_settle_by_ids_finds_an_answered_payment_without_a_row():
    result = load.StageResult(name="s", rate=1, seconds=1, sent=4, answered=3,
                              answered_ids=["load-r-s-0-0", "load-r-s-0-1", "load-r-s-0-2"])

    class Stats:
        async def get(self, path, headers=None):
            return httpx.Response(200, json={"processed": 3, "completion": {"pending": 0, "done": 3, "failed": 0}})

    stored = {"load-r-s-0-0", "load-r-s-0-2", "load-r-s-0-3"}  # 0-1 answered but missing; 0-3 unanswered yet stored
    before = {"processed": 0, "pending": 0, "failed": 0}
    settle = asyncio.run(load.settle(Stats(), {}, before, result, timeout=5, stored_ids=lambda prefix: stored))
    assert settle["check"] == "by id"
    assert settle["answered_missing"] == 1 and settle["nothing_lost"] is False
    assert settle["unanswered"] == 1 and settle["unanswered_recorded"] == 1

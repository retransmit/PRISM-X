"""What the service exposes for the bank's monitoring: /metrics in the Prometheus format.

Requests are counted and timed by route template, never by path, so no transaction or
card id becomes a label; nothing here carries cardholder data. The backlog of work after
the answer and the serving bundle are read when scraped. With several service processes
(``prism-serve`` and ``api.processes``) prometheus_client's multi-process mode sums the
counters of every process.
"""

from __future__ import annotations

import os
import time
from typing import Iterable

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, multiprocess
from prometheus_client.core import GaugeMetricFamily, Metric
from starlette.requests import Request

from prism import config

MULTIPROCESS_DIR = "PROMETHEUS_MULTIPROC_DIR"

REQUESTS = Counter(
    "prism_http_requests_total", "Requests answered, by method, route template and status.",
    ["method", "route", "status"], registry=None,
)
DURATION = Histogram(
    "prism_http_request_duration_seconds", "Time from request to answer, by route template.",
    ["route"], buckets=tuple(float(b) for b in config.get("metrics.latency_buckets_seconds")), registry=None,
)
PREDICTIONS = Counter(
    "prism_predictions_total", "Payments scored, by champion model and whether it raised an alert.",
    ["model", "flagged"], registry=None,
)


METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")


def method_of(request: Request) -> str:
    """The request's method, or "other": a client cannot mint new label values."""
    return request.method if request.method in METHODS else "other"


def route_of(request: Request) -> str:
    """The route template the request matched (/api/v1/transactions), or "unmatched"."""
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


class RequestMetrics:
    """Counts and times every HTTP request, as plain ASGI middleware: it only watches the
    response's status go by, adding no task or stream to the request's path."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status: dict[str, int] = {}

        async def watch(message) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, watch)
        finally:
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            method = scope["method"] if scope["method"] in METHODS else "other"
            REQUESTS.labels(method, route, str(status.get("code", 500))).inc()
            DURATION.labels(route).observe(time.perf_counter() - started)


def count_prediction(model: str, flagged: bool) -> None:
    PREDICTIONS.labels(model, "true" if flagged else "false").inc()


class _ProcessMetrics:
    """This process's own metrics, for a registry built per scrape."""

    def collect(self) -> Iterable[Metric]:
        for metric in (REQUESTS, DURATION, PREDICTIONS):
            yield from metric.collect()


# The backlog read from the audit log, kept for metrics.cache_seconds, so scrapes (however
# frequent) cost the database at most one read per window.
_backlog_cache: dict = {}


def _backlog() -> dict:
    from prism.api import db

    now = time.monotonic()
    if _backlog_cache and now - _backlog_cache["at"] < float(config.get("metrics.cache_seconds")):
        return _backlog_cache["summary"]
    summary = db.completion_summary()
    _backlog_cache.update(at=now, summary=summary)
    return summary


class _AuditLogMetrics:
    """The backlog after the answer, from the audit log (cached for metrics.cache_seconds)."""

    def collect(self) -> Iterable[Metric]:
        up = GaugeMetricFamily("prism_audit_log_up", "1 when the audit log answered this scrape.")
        try:
            summary = _backlog()
        except Exception:  # noqa: BLE001  a scrape must answer whatever the database does
            up.add_metric([], 0.0)
            yield up
            return
        up.add_metric([], 1.0)
        yield up
        rows = GaugeMetricFamily("prism_completion_rows", "Audit rows by the state of the work after the answer.",
                                 labels=["state"])
        for state in ("pending", "done", "failed"):
            rows.add_metric([state], float(summary[state]))
        yield rows
        oldest = summary["oldest_pending_seconds"]
        yield GaugeMetricFamily("prism_completion_oldest_pending_seconds",
                                "How long the oldest pending row has waited.", value=float(oldest or 0.0))
        wait = summary["answer_to_done_p99_seconds"]
        yield GaugeMetricFamily("prism_completion_answer_to_done_p99_seconds",
                                "p99 time from answer to finished, over the recent window.", value=float(wait or 0.0))


class _ServingMetrics:
    """Which bundle and champion this process serves."""

    def collect(self) -> Iterable[Metric]:
        from prism.api import main

        info = GaugeMetricFamily("prism_serving_info", "The serving bundle and champion (value 1).",
                                 labels=["track", "bundle_id", "primary_model"])
        engine = main.engine
        if engine is not None:
            info.add_metric([engine.schema.name, str(getattr(engine, "bundle_id", None) or main.serving_bundle),
                             str(engine.primary)], 1.0)
        yield info


def exposition() -> bytes:
    """The /metrics body: every process's counters (or this one's), the backlog and the serving bundle."""
    registry = CollectorRegistry()
    if os.environ.get(MULTIPROCESS_DIR):
        multiprocess.MultiProcessCollector(registry)
    else:
        registry.register(_ProcessMetrics())
    registry.register(_AuditLogMetrics())
    registry.register(_ServingMetrics())
    return generate_latest(registry)

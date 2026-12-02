"""The worker: finishes what follows each answer, from the audit log.

    python -m prism.worker        (or prism-worker)

``/predict`` writes a row as pending and answers. A worker leases pending rows, adds
the challengers' scores and, for an alert, the explanation, using the model bundle
recorded on the row, and closes the row: done, or failed with the reason once its
attempts run out. Nothing is held in memory that a crash could lose: a row a dead
worker leased is taken again when its lease runs out.
"""

from __future__ import annotations

import logging
import signal
import threading
from pathlib import Path
from typing import Any

from prism import config, logs, tracks
from prism.api import db
from prism.api.inference import InferenceEngine
from prism.live import bundles


log = logging.getLogger("prism.worker")


class BundleMissing(RuntimeError):
    """The bundle a row was scored with is no longer on disk."""


class CompletionFailed(RuntimeError):
    """A part of the work failed; ``scores`` and ``explanation`` are what the other
    parts produced, kept if the row runs out of attempts."""

    def __init__(self, message: str, scores: list[dict[str, Any]], explanation: dict[str, Any] | None) -> None:
        super().__init__(message)
        self.scores = scores
        self.explanation = explanation


class BundleEngines:
    """Engines by bundle id, loaded on first use and kept. ``preloaded`` seeds engines
    already in memory (the service's serving engine, a test's fixture)."""

    def __init__(self, schema: tracks.TrackSchema, preloaded: dict[str, InferenceEngine] | None = None) -> None:
        self.schema = schema
        self._engines: dict[str, InferenceEngine] = dict(preloaded or {})
        self._lock = threading.Lock()

    def directory(self, bundle_id: str) -> Path:
        if bundle_id == bundles.OFFLINE:
            return self.schema.model_dir
        return bundles.root(self.schema) / bundle_id

    def load(self, bundle_id: str) -> InferenceEngine:
        """The bundle's engine as it is on disk now."""
        directory = self.directory(bundle_id)
        if not directory.is_dir():
            raise BundleMissing(f"Bundle {bundle_id} is not on disk at {directory}")
        return InferenceEngine(model_dir=directory, track=self.schema.name).load()

    def get(self, bundle_id: str) -> InferenceEngine:
        with self._lock:
            if bundle_id not in self._engines:
                self._engines[bundle_id] = self.load(bundle_id)
            return self._engines[bundle_id]

    def matching(self, bundle_id: str, fingerprint: str | None) -> InferenceEngine:
        """The bundle's engine, provided it holds the models a row was scored with. An
        engine in memory that differs is replaced by the one on disk; if that differs
        too, the models were replaced since the row was scored, and nothing here may
        explain it."""
        engine = self.get(bundle_id)
        if not fingerprint or engine.fingerprint == fingerprint:
            return engine
        fresh = self.load(bundle_id)
        with self._lock:
            self._engines[bundle_id] = fresh
        if fresh.fingerprint != fingerprint:
            raise RuntimeError(
                f"The models of bundle {bundle_id} changed after this row was scored "
                f"(scored with {fingerprint}, now {fresh.fingerprint or 'unknown'}); "
                "its explanation would describe models that did not decide it"
            )
        return fresh


def complete(engines: BundleEngines, row: db.PendingRow) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The challengers' scores and, for an alert, the explanation, for one row. Each
    part stands on its own: a challenger that fails must not cost the alert its
    explanation, nor the other way round. Any failure raises CompletionFailed with
    what the other part produced."""
    scores = list(row.scores)
    try:
        engine = engines.matching(row.bundle_id, row.model_fingerprint)
        features = {k: v for k, v in row.request.items() if k not in ("transaction_id", "merchant")}
    except Exception as exc:  # noqa: BLE001  recorded on the row by drain
        raise CompletionFailed(f"{type(exc).__name__}: {exc}", scores, None) from exc
    errors: list[str] = []
    try:
        # The challengers score the row as an array; only an explanation needs the frame.
        scores = scores + engine.challenger_scores(features)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"challengers: {type(exc).__name__}: {exc}")
    explanation = None
    if row.flagged or not config.get("api.explain_when_flagged_only", True):
        try:
            explanation = engine.explain(engine.frame_for(features), raw=features)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"explanation: {type(exc).__name__}: {exc}")
    if errors:
        raise CompletionFailed("; ".join(errors), scores, explanation)
    return scores, explanation


def drain(engines: BundleEngines, *, max_rows: int | None = None) -> int:
    """Finish pending rows until none can be claimed or ``max_rows`` are closed;
    return how many were closed (done or failed)."""
    batch = int(config.get("worker.batch_size"))
    lease = float(config.get("worker.lease_seconds"))
    max_attempts = int(config.get("worker.max_attempts"))
    closed = 0
    while max_rows is None or closed < max_rows:
        wanted = batch if max_rows is None else min(batch, max_rows - closed)
        rows = db.claim_pending(wanted, lease, max_attempts=max_attempts)
        if not rows:
            break
        for row in rows:
            # Counted as work begins, so a worker that dies mid-batch charges only this row.
            attempts = db.start_attempt(row.transaction_id)
            try:
                scores, explanation = complete(engines, row)
            except CompletionFailed as failure:
                if attempts >= max_attempts:
                    closed += db.finish_row(
                        row.transaction_id, failure.scores, failure.explanation, error=str(failure)
                    )
                else:
                    db.release_row(row.transaction_id, str(failure))
                continue
            closed += db.finish_row(row.transaction_id, scores, explanation)
    return closed


def run(engines: BundleEngines, stop: threading.Event) -> None:
    """Drain, then wait ``worker.poll_seconds``, until ``stop`` is set. A failure of
    the database is printed and retried on the next round; the rows stay pending."""
    poll = float(config.get("worker.poll_seconds"))
    while not stop.is_set():
        try:
            drain(engines)
        except Exception as exc:  # noqa: BLE001  the queue is in the database; try again
            # Types only: a database error's text carries its SQL and bound parameters (card
            # ids, transaction ids), and the driver's own message can quote key values too.
            cause = getattr(exc, "orig", None)
            log.error(
                "the queue could not be drained (%s%s); retrying",
                type(exc).__name__,
                f" from {type(cause).__name__}" if cause is not None else "",
            )
        stop.wait(poll)


def main() -> None:
    logs.setup()
    db.init_db()
    schema = tracks.active()
    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    log.info(f"track {schema.name}, audit log {db.database_identity()}")
    run(BundleEngines(schema), stop)


if __name__ == "__main__":
    main()

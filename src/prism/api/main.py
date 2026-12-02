"""Module 5: the FastAPI inference service (§6.2.2).

    uvicorn prism.api.main:app --reload

Endpoints (all under /api/v1):
    GET  /health        readiness + which models loaded
    POST /predict       score one transaction, explain it if flagged
    POST /explain       force a SHAP explanation regardless of risk
    GET  /metrics       throughput, latency, benchmark table
    GET  /transactions  recent audit-log rows, for the dashboard feed
    POST /decisions     an analyst verdict or a cardholder response, append-only
    GET  /stats         counters from the audit log for the boards
    POST /labels        a label as the bank learns it, from the label feed's credential
    GET  /drift         input and score drift of the serving bundle (Indian track)
    GET  /live          the serving bundle, the labels received and the last retrains
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from sqlalchemy.exc import SQLAlchemyError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from prism import config, logs, tracks, worker
from prism.api import auth, db, schemas, telemetry
from prism.api.auth import Principal, requires
from prism.api.inference import InferenceEngine
from prism.api.schemas import (
    DecisionIn,
    DemoSessionIn,
    DecisionOut,
    DriftOut,
    LiveOut,
    LabelIn,
    LabelOut,
    MetricsOut,
    PredictionOut,
    StatsOut,
    TransactionIn,
)
from prism.features import velocity
from prism.live import bundles, drift

log = logging.getLogger("prism.api")

engine: InferenceEngine | None = None
# Why no engine is served, for /health, when loading refused or failed.
engine_error: str | None = None
# The bundle the engine was loaded from ("offline" for models/<track>/), and why the
# bundle the pointer names is not the one serving, when it could not be loaded.
serving_bundle: str = bundles.OFFLINE
bundle_error: str | None = None
_poll = {"at": float("-inf"), "pointer": None}
# The last drift report, reused for live.drift_refresh_seconds.
_drift_cache: dict = {}
_poll_lock = threading.Lock()


def _load_serving_engine() -> InferenceEngine:
    """The engine of the bundle the pointer names; the offline directory when that
    bundle cannot be loaded, with the reason kept for /health."""
    global serving_bundle, bundle_error
    schema = tracks.active()
    bundle_id, directory = bundles.OFFLINE, schema.model_dir
    if bundles.live_enabled():
        try:
            bundle_id, directory = bundles.serving_dir(schema)
        except ValueError as exc:
            bundle_error = str(exc)
            log.warning(f"{bundle_error}; serving the offline directory")
    if bundle_id != bundles.OFFLINE:
        try:
            loaded = InferenceEngine(model_dir=directory, track=schema.name).load()
            loaded.bundle_id = bundle_id
            serving_bundle, bundle_error = bundle_id, None
            return loaded
        except Exception as exc:  # noqa: BLE001  a broken bundle must not keep the service down
            bundle_error = f"Bundle {bundle_id} at {directory} could not be loaded: {exc}"
            log.warning(f"{bundle_error}; serving the offline directory")
    serving_bundle = bundles.OFFLINE
    loaded = InferenceEngine().load()
    loaded.bundle_id = bundles.OFFLINE
    return loaded


def _poll_bundle() -> None:
    """Swap to the bundle the pointer names, at most once per live.bundle_poll_seconds.

    The check is a stat of the pointer file; only a changed pointer reads it. The new
    engine is loaded in full (warm-up included) before it replaces the serving one, and
    a bundle that fails to load leaves the serving engine in place with the reason on
    /health. A refused bundle is tried again whenever the pointer is rewritten, so a bundle
    repaired and promoted again under the same id is served.
    """
    global engine, engine_error, serving_bundle, bundle_error
    if not bundles.live_enabled():
        return
    interval = float(config.get("live.bundle_poll_seconds", 5))
    now = time.monotonic()
    if now - _poll["at"] < interval or not _poll_lock.acquire(blocking=False):
        return
    try:
        _poll["at"] = now
        schema = engine.schema if engine is not None else tracks.active()
        pointer = bundles.pointer_path(schema)
        try:
            stamp = pointer.stat().st_mtime_ns
        except FileNotFoundError:
            stamp = None
        if stamp == _poll["pointer"]:
            return
        _poll["pointer"] = stamp
        try:
            bundle_id, directory = bundles.serving_dir(schema)
        except ValueError as exc:
            bundle_error = str(exc)
            log.warning(f"{bundle_error}; still serving {serving_bundle}")
            return
        if bundle_id == serving_bundle:
            return
        try:
            loaded = InferenceEngine(model_dir=directory, track=schema.name).load()
        except Exception as exc:  # noqa: BLE001
            bundle_error = f"Bundle {bundle_id} at {directory} could not be loaded: {exc}"
            log.warning(f"{bundle_error}; still serving {serving_bundle}")
            return
        loaded.bundle_id = bundle_id
        engine, engine_error = loaded, None
        serving_bundle, bundle_error = bundle_id, None
        schemas.set_active_schema(loaded.schema)
        log.info(f"serving bundle {bundle_id} (primary {loaded.primary})")
    finally:
        _poll_lock.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, engine_error
    global bundle_error
    logs.setup()
    # Settings that would serve the wrong people stop the service before it listens.
    auth.check_auth_settings()
    db.init_db()
    _poll.update({"at": float("-inf"), "pointer": None})
    _drift_cache.clear()
    bundle_error = None
    try:
        engine = _load_serving_engine()
        engine_error = None
        try:
            _poll["pointer"] = bundles.pointer_path(engine.schema).stat().st_mtime_ns
        except FileNotFoundError:
            _poll["pointer"] = None
        # Requests are validated against the track the engine serves, so a
        # payload from the other track is a 422 naming the track, not a 500.
        schemas.set_active_schema(engine.schema)
        log.info(f"track: {engine.schema.name}")
        log.info(f"loaded models: {', '.join(engine.models)}")
        log.info(f"primary model: {engine.primary}")
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        # Start anyway so /health can explain what is wrong (no models, an
        # unvouched directory, a model calibrated under an earlier form),
        # rather than the server refusing to boot with a stack trace.
        log.warning(f"STARTING WITHOUT MODELS: {exc}")
        engine = None
        engine_error = str(exc)
    stop, thread = _start_embedded_worker()
    yield
    if stop is not None:
        stop.set()
        thread.join(timeout=10.0)


def _start_embedded_worker() -> tuple[threading.Event | None, threading.Thread | None]:
    """In development the worker runs as a thread of the service (worker.embedded), so
    one command gives explained alerts; a deployment runs prism-worker instead."""
    if not config.flag("worker.embedded"):
        return None, None
    schema = engine.schema if engine is not None else tracks.active()
    preloaded = {serving_bundle: engine} if engine is not None else None
    stop = threading.Event()
    thread = threading.Thread(
        target=worker.run, args=(worker.BundleEngines(schema, preloaded=preloaded), stop),
        name="prism-embedded-worker", daemon=True,
    )
    thread.start()
    log.info("embedded worker started")
    return stop, thread


app = FastAPI(
    title="Prism: Explainable Fraud Detection",
    description="Real-time scoring with per-transaction SHAP attribution.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(telemetry.RequestMetrics)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get("api.cors_origins", ["http://localhost:5173"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SQLAlchemyError)
async def audit_log_unreachable(request, exc: SQLAlchemyError):
    """Any endpoint whose audit-log read or write fails answers 503, so a caller (an
    authorisation switch) can retry or fall back; a payment is never answered without
    its row."""
    return JSONResponse(
        status_code=503,
        content={"detail": f"The audit log could not be reached, so the request was not served: {type(exc).__name__}."},
    )


def get_engine() -> InferenceEngine:
    """FastAPI dependency yielding the loaded engine.

    A dependency rather than a module-global lookup so tests can substitute a
    fixture-built engine via ``app.dependency_overrides``. Read directly from
    the global, the service tier is untestable without a trained model sitting
    on disk at the configured path.
    """
    _poll_bundle()
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="No models loaded. Run `python -m prism.training.train` and restart.",
        )
    return engine


def get_engine_optional() -> InferenceEngine | None:
    """Non-raising counterpart to get_engine.

    /health must be able to report the *absence* of an engine rather than 503,
    so it cannot depend on get_engine, but it still needs to be overridable in
    tests, which a bare global read is not.
    """
    _poll_bundle()
    return engine


@app.get("/metrics")
def metrics_exposition(_caller: Principal = Depends(requires("monitor"))) -> Response:
    """The Prometheus metrics: requests, latency, predictions, the backlog after the answer
    and the serving bundle. No cardholder data. Needs the monitor role, which reads nothing
    else, so the bank's Prometheus holds a token that cannot read payments."""
    if not config.get("metrics.enabled", True):
        raise HTTPException(status_code=404, detail="Metrics are off on this service (metrics.enabled).")
    from prometheus_client import CONTENT_TYPE_LATEST

    return Response(content=telemetry.exposition(), media_type=CONTENT_TYPE_LATEST)


@app.get("/healthz")
def healthz() -> dict:
    """Liveness: the process answers. An orchestrator restarts a process that stops answering."""
    return {"status": "alive"}


@app.get("/readyz")
def readyz(active: InferenceEngine | None = Depends(get_engine_optional)) -> JSONResponse:
    """Readiness: models loaded and the audit log answering. A process that is not ready
    gets no traffic but is not restarted, since it may only be waiting."""
    if active is None:
        return JSONResponse(status_code=503, content={"status": "not_ready", "detail": f"No models loaded: {engine_error}"})
    try:
        db.ping()
    except SQLAlchemyError as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "detail": f"The audit log does not answer: {type(exc).__name__}."},
        )
    return JSONResponse(content={"status": "ready"})


@app.get("/api/v1/health")
def health(active: InferenceEngine | None = Depends(get_engine_optional)) -> dict:
    return {
        "status": "ready" if active else "no_models",
        "track": active.schema.name if active else tracks.active().name,
        "models": sorted(active.models) if active else [],
        "primary_model": active.primary if active else None,
        "explainer": bool(active and active.explainer),
        "detail": None if active else engine_error,
        "bundle_id": serving_bundle if active else None,
        "bundle_error": bundle_error,
    }


def _history_for(active: InferenceEngine, features: dict) -> list:
    """The card's earlier transactions from the audit log, for the velocity
    features (design D3). Empty on a track that derives nothing."""
    schema = active.schema
    if not schema.derived_columns or not schema.card_column:
        return []
    return db.card_history(
        str(features[schema.card_column]),
        before=float(features[schema.time_column]),
        window_seconds=velocity.longest_window(),
    )


def _request_hash(transaction: TransactionIn) -> str:
    """A digest of the request as received, for idempotent retries."""
    canonical = json.dumps(transaction.model_dump(mode="json", exclude_none=True), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _prediction_from_row(row: db.TransactionLog) -> PredictionOut:
    return PredictionOut(
        transaction_id=row.transaction_id,
        flagged=row.flagged,
        primary_model=row.primary_model,
        risk_score=row.risk_score,
        scores=json.loads(row.scores_json),
        explanation=json.loads(row.explanation_json) if row.explanation_json else None,
        latency_ms=row.latency_ms,
        received_at=_iso_utc(row.received_at),
    )


def _stored_or_conflict(transaction_id: str, request_hash: str) -> PredictionOut | None:
    """The stored decision for a retry of the same request; a 409 for a
    different request under the same id; None when the id is new. A row
    without a hash predates the hash and answers any retry."""
    existing = db.find_transaction(transaction_id)
    if existing is None:
        return None
    if existing.request_hash in (None, request_hash):
        return _prediction_from_row(existing)
    raise HTTPException(
        status_code=409,
        detail=f"Transaction {transaction_id} was already scored from a different request; ids are unique.",
    )


@app.post("/api/v1/predict", response_model=PredictionOut)
def predict(
    transaction: TransactionIn,
    _caller: Principal = Depends(requires("scorer")),
    active: InferenceEngine = Depends(get_engine),
) -> PredictionOut:
    started = time.perf_counter()
    features = transaction.to_feature_dict()
    transaction_id = transaction.transaction_id or str(uuid.uuid4())
    request_hash = _request_hash(transaction)
    stored = _stored_or_conflict(transaction_id, request_hash)
    if stored is not None:
        return stored

    try:
        result = active.score(features, history=_history_for(active, features))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # The log keeps the track's own amount and clock, the merchant category
    # and the channel type, so it can answer the next history query for this card.
    schema = active.schema
    scored = result["features"]
    # One instant for the answer and the audit row, so a retry answered from
    # the row reports the same time the first answer did.
    received_at = datetime.now(timezone.utc)
    # The service time stored and answered: everything up to the audit write. The write
    # itself cannot be timed into the row it commits.
    service_ms = (time.perf_counter() - started) * 1000
    try:
        db.log_transaction(
            transaction_id=transaction_id,
            features=scored,
            primary_model=result["primary_model"],
            risk_score=result["risk_score"],
            flagged=result["flagged"],
            latency_ms=service_ms,
            scores=result["scores"],
            context=transaction.context(),
            amount=float(scored[schema.amount_column]),
            time_feature=float(scored[schema.time_column]),
            mcc=str(scored[velocity.MCC_COLUMN]) if velocity.MCC_COLUMN in scored else None,
            channel_type=str(scored[velocity.CHANNEL_COLUMN]) if velocity.CHANNEL_COLUMN in scored else None,
            request_hash=request_hash,
            received_at=received_at,
            request={**scored, "transaction_id": transaction_id, "merchant": transaction.merchant},
            # The engine that scored the row names its bundle, so a swap between the
            # engine's lookup and this write cannot credit the row to the next bundle.
            bundle_id=getattr(active, "bundle_id", None) or serving_bundle,
            model_fingerprint=getattr(active, "fingerprint", None) or None,
        )
    except db.DuplicateTransaction:
        # Two identical requests raced; the first one's row is the answer.
        return _stored_or_conflict(transaction_id, request_hash)
    except SQLAlchemyError as exc:
        # No row, no answer: a payment Prism cannot record is not one it may answer.
        raise HTTPException(
            status_code=503,
            detail=f"The audit log could not be written, so the payment was not answered: {type(exc).__name__}.",
        ) from exc

    telemetry.count_prediction(result["primary_model"], bool(result["flagged"]))
    # The answer goes out now; a worker adds the challengers and the explanation.
    return PredictionOut(
        transaction_id=transaction_id,
        flagged=result["flagged"],
        primary_model=result["primary_model"],
        risk_score=result["risk_score"],
        scores=result["scores"],
        explanation=None,
        latency_ms=service_ms,
        received_at=received_at.isoformat(),
    )


@app.post("/api/v1/explain")
def explain(
    transaction: TransactionIn,
    _caller: Principal = Depends(requires("analyst")),
    active: InferenceEngine = Depends(get_engine),
) -> dict:
    """SHAP attribution for any transaction, flagged or not."""
    if active.explainer is None:
        raise HTTPException(
            status_code=501,
            detail=f"No SHAP explainer wired for model {active.primary!r}.",
        )
    features = transaction.to_feature_dict()
    try:
        result = active.score(features, history=_history_for(active, features))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return active.explain(active.frame_for(result["features"]), raw=result["features"]) or {}


@app.get("/api/v1/metrics", response_model=MetricsOut)
def metrics(
    _caller: Principal = Depends(requires("viewer")), active: InferenceEngine = Depends(get_engine)
) -> MetricsOut:
    processed, flagged = db.counts()

    benchmark_path = active.schema.metrics_dir / "benchmark.json"
    benchmark = (
        json.loads(benchmark_path.read_text(encoding="utf-8"))
        if benchmark_path.exists()
        else None
    )

    curves_path = active.schema.metrics_dir / "pr_curves.json"
    pr_curves = (
        json.loads(curves_path.read_text(encoding="utf-8"))
        if curves_path.exists()
        else None
    )

    return MetricsOut(
        track=active.schema.name,
        models=sorted(active.models),
        thresholds={name: active.threshold_for(name) for name in active.models},
        processed=processed,
        flagged=flagged,
        mean_latency_ms=db.mean_latency(int(config.get("api.stats_window", 1000))),
        benchmark=benchmark,
        pr_curves=pr_curves,
    )


@app.get("/api/v1/stats", response_model=StatsOut)
def stats(_caller: Principal = Depends(requires("viewer"))) -> StatsOut:
    """Counters from the audit log. Needs no models, so it never 503s."""
    summary = db.stats(window=int(config.get("api.stats_window", 1000)))
    summary["completion"] = db.completion_summary()
    for key in ("first_received_at", "last_received_at"):
        if summary[key] is not None:
            summary[key] = _iso_utc(datetime.fromisoformat(summary[key]))
    return StatsOut(**summary)


def _iso_utc(moment: datetime) -> str:
    """ISO 8601 with an explicit offset.

    Every timestamp here is written in UTC, but SQLite hands them back naive,
    and a browser parses a naive ISO string as local time. Saying +00:00
    keeps a clock in Mumbai from showing the UTC hour as the local one.
    """
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    # Postgres hands timestamptz back in the server's own zone; the API speaks UTC.
    return moment.astimezone(timezone.utc).isoformat()


def _decision_dict(decision: db.Decision | None) -> dict | None:
    if decision is None:
        return None
    return {
        "transaction_id": decision.transaction_id,
        "actor": decision.actor,
        "actor_subject": decision.actor_subject,
        "verdict": decision.verdict,
        "note": decision.note,
        "decided_at": _iso_utc(decision.decided_at),
    }


@app.get("/api/v1/transactions")
def transactions(
    limit: int = 50,
    flagged: bool | None = None,
    card_id: str | None = None,
    completion: Literal["pending", "done", "failed"] | None = None,
    _caller: Principal = Depends(requires("viewer")),
) -> list[dict]:
    """Recent audit-log rows: the feed (no filter), the alert queue
    (flagged=true), one cardholder's history (card_id), and the rows whose work after
    the answer is pending or failed (completion), for an operator."""
    rows = db.recent(limit=min(limit, 500), flagged=flagged, card_id=card_id, completion=completion)
    decisions = db.latest_decisions([row.transaction_id for row in rows])
    return [
        {
            "transaction_id": row.transaction_id,
            "received_at": _iso_utc(row.received_at),
            "amount": row.amount,
            "risk_score": row.risk_score,
            "flagged": row.flagged,
            "primary_model": row.primary_model,
            "latency_ms": row.latency_ms,
            "card_id": row.card_id,
            "merchant": row.merchant,
            "channel": row.channel,
            "currency": row.currency,
            "scores": json.loads(row.scores_json),
            "explanation": json.loads(row.explanation_json)
            if row.explanation_json
            else None,
            "completion": row.completion,
            "completion_error": row.completion_error,
            "decisions": {
                "analyst": _decision_dict(decisions.get(row.transaction_id, {}).get("analyst")),
                "customer": _decision_dict(decisions.get(row.transaction_id, {}).get("customer")),
            },
        }
        for row in rows
    ]


# The tokens config.local.yaml.example ships with; a deployment that kept
# them would accept verdicts from anyone who read the example.
# The roles each demo persona acts as. The scorer and the label feed are never handed out.
DEMO_PERSONA_ROLES = {
    "analyst": ("analyst",),
    "customer": ("customer", "viewer"),
    "admin": ("analyst", "customer"),
    "guest": ("viewer",),
}


@app.post("/api/v1/demo/session")
def demo_session(session: DemoSessionIn) -> dict:
    """The verdict credentials of a demo persona's roles, so a demo signs in with one
    click. Anyone who can reach the service can ask, so it answers only when the
    deployment sets api.demo_login, which a deployment real people use never does."""
    if not config.get("api.demo_login", False):
        raise HTTPException(
            status_code=404,
            detail="Demo login is off on this service (api.demo_login); verdicts need each role's own credential.",
        )
    roles = DEMO_PERSONA_ROLES[session.role]
    credentials = auth.static_credentials()
    return {"role": session.role, "credentials": {name: credentials[name] for name in roles if name in credentials}}


@app.get("/api/v1/auth/config")
def auth_config() -> dict:
    """How the dashboard signs in here: static tokens (development and the demo) or the
    bank's OpenID Connect provider. Open, so a dashboard can ask before anyone signs in."""
    mode = str(config.get("auth.mode"))
    oidc_mode = mode == "oidc"
    return {
        "mode": mode,
        "demo_login": bool(config.get("api.demo_login", False)) and not oidc_mode,
        "issuer": str(config.get("auth.oidc.issuer")) if oidc_mode else None,
        "client_id": str(config.get("auth.oidc.client_id")) if oidc_mode else None,
        "scopes": str(config.get("auth.oidc.scopes")) if oidc_mode else None,
    }


@app.get("/api/v1/auth/me")
def auth_me(caller: Principal = Depends(auth.current_principal)) -> dict:
    """The signed-in caller and every role it holds, implied ones included."""
    return {"subject": caller.subject, "roles": sorted(auth.implied_roles(caller.roles))}


def _live_track_only() -> tracks.TrackSchema:
    """The live loop needs a stream and delayed labels; only the Indian track has them."""
    schema = schemas.active_schema()
    if schema.contract_feed is None:
        raise HTTPException(
            status_code=404,
            detail=f"The live loop runs on the Indian track only; this service serves {schema.name}.",
        )
    return schema


def _label_dict(row: db.Label) -> dict:
    return {
        "transaction_id": row.transaction_id,
        "label": row.label,
        "source": row.source,
        "known_at": row.known_at,
        "recorded_at": _iso_utc(row.recorded_at),
    }


@app.post("/api/v1/decisions", response_model=DecisionOut, status_code=201)
def decide(decision: DecisionIn, caller: Principal = Depends(requires("analyst", "customer"))) -> DecisionOut:
    """Record an analyst verdict or a cardholder response, as the role the
    credential holds (analyst when it holds both), with the credential's subject.
    Append-only."""
    actor = "analyst" if caller.has("analyst") else "customer"
    # A verdict is a label the bank now knows, from the moment the stream has reached;
    # both are written in one commit, so neither survives without the other.
    clock = db.stream_clock()
    stored = db.record_decision(
        transaction_id=decision.transaction_id,
        actor=actor,
        verdict=decision.verdict,
        note=decision.note,
        label_known_at=clock if clock is not None else 0.0,
        actor_subject=caller.subject,
    )
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail=f"Transaction {decision.transaction_id} is not in the audit log.",
        )
    return DecisionOut(**_decision_dict(stored))


@app.get("/api/v1/live", response_model=LiveOut)
def live_state(
    _caller: Principal = Depends(requires("viewer")),
    _schema: tracks.TrackSchema = Depends(_live_track_only),
    active: InferenceEngine = Depends(get_engine),
) -> LiveOut:
    """The loop at a glance: the serving bundle and its champion, the labels received by
    source and the last retrains with their verdicts."""
    if not bundles.live_enabled():
        raise HTTPException(
            status_code=404,
            detail="The live loop is not switched on for this service; start it with PRISM_LIVE=1.",
        )
    return LiveOut(
        bundle_id=serving_bundle,
        champion=active.primary,
        labels=db.label_counts(),
        events=bundles.events(active.schema)[-int(config.get("live.events_shown", 20)):],
    )


@app.get("/api/v1/drift", response_model=DriftOut)
def drift_report(
    _caller: Principal = Depends(requires("viewer")),
    _schema: tracks.TrackSchema = Depends(_live_track_only),
    active: InferenceEngine = Depends(get_engine),
) -> DriftOut:
    """The serving bundle's drift: its reference against the service's most recent rows."""
    reference = drift.load(active.model_dir)
    if reference is None:
        raise HTTPException(
            status_code=409,
            detail=f"The serving models have no drift reference in {active.model_dir}; retrain them "
            f"(python -m prism.training.train --track {active.schema.name}) or promote a bundle.",
        )
    s = dict(config.get("live"))
    key = (str(active.model_dir), serving_bundle, db.database_identity())
    cached = _drift_cache.get("report")
    if (
        cached is not None
        and _drift_cache.get("key") == key
        and time.monotonic() - _drift_cache["at"] < float(s["drift_refresh_seconds"])
    ):
        return cached
    rows, scores, scored_by = db.recent_scored(int(s["drift_window_rows"]))
    needed = int(s["drift_min_rows"])
    if len(rows) < needed:
        raise HTTPException(
            status_code=409,
            detail=f"Drift needs at least {needed} scored rows in the audit log; it holds {len(rows)}.",
        )
    # Score drift compares the serving bundle's own scores with its reference; rows another
    # bundle scored would measure the change of model, not of traffic.
    own = [score for score, bundle in zip(scores, scored_by) if bundle == serving_bundle]
    report = drift.report(
        reference, pd.DataFrame(rows), np.asarray(own, dtype=float) if len(own) >= needed else None, s
    )
    answer = DriftOut(**report, score_rows=len(own), bundle_id=serving_bundle)
    _drift_cache.update({"key": key, "at": time.monotonic(), "report": answer})
    return answer


@app.post("/api/v1/labels", response_model=LabelOut, status_code=201)
def post_label(
    label: LabelIn,
    response: Response,
    _caller: Principal = Depends(requires("label_feed")),
    _schema: tracks.TrackSchema = Depends(_live_track_only),
) -> LabelOut:
    """A label as the bank learns it: an investigator's verdict, a chargeback or a clean
    maturity. 201 when stored, 200 with the stored row for a repeat."""
    stored, written = db.record_label(
        transaction_id=label.transaction_id,
        label=label.discovered_label,
        source=label.label_source,
        known_at=label.discovery_time_seconds,
    )
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail=f"Transaction {label.transaction_id} is not in the audit log; a label needs a scored transaction.",
        )
    if not written:
        response.status_code = 200
    return LabelOut(**_label_dict(stored))

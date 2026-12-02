"""The worker finishes the work after the answer: the challengers' scores and, for an
alert, the explanation, with the model bundle that scored the row."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("xgboost")

from prism import config, tracks  # noqa: E402
from prism.api import db  # noqa: E402
from prism.api.inference import InferenceEngine  # noqa: E402
from prism import worker  # noqa: E402

from tests.ulb_deployment import FEATURES  # noqa: E402


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    api = config.load_config()["api"]
    # The temporary deployment records no manifest, so there is no champion for auto.
    monkeypatch.setitem(api, "primary_model", "xgboost")
    monkeypatch.setitem(config.load_config()["worker"], "max_attempts", 3)
    db.init_db(f"sqlite:///{(tmp_path / 'audit.db').as_posix()}")
    yield
    db.dispose()


@pytest.fixture
def engine(trained):
    model_dir, _, _ = trained
    return InferenceEngine(model_dir).load()


def _score_and_log(engine: InferenceEngine, payload: dict, bundle_id: str = "offline") -> dict:
    """Score and log a payment the way /predict does, leaving the row pending."""
    features = {name: payload[name] for name in FEATURES}
    result = engine.score(features)
    db.log_transaction(
        transaction_id=payload["transaction_id"],
        features=result["features"],
        primary_model=result["primary_model"],
        risk_score=result["risk_score"],
        flagged=result["flagged"],
        latency_ms=result["latency_ms"],
        scores=result["scores"],
        request={**result["features"], "transaction_id": payload["transaction_id"], "merchant": None},
        bundle_id=bundle_id,
        model_fingerprint=engine.fingerprint,
    )
    return result


def _engines(engine: InferenceEngine, bundle_id: str = "offline") -> worker.BundleEngines:
    return worker.BundleEngines(tracks.active(), preloaded={bundle_id: engine})


def _row(transaction_id: str):
    return db.find_transaction(transaction_id)


def test_drain_completes_a_flagged_row_like_the_service_did(engine, trained):
    _, _, fraud = trained
    result = _score_and_log(engine, fraud)
    assert result["flagged"], "the fixture's fraud row must be an alert"

    assert worker.drain(_engines(engine)) == 1

    row = _row("txn-fraud")
    assert row.completion == "done"
    assert {s["model_name"] for s in json.loads(row.scores_json)} == {"xgboost", "isolation_forest"}
    expected = engine.explain(engine.frame_for(result["features"]), raw=result["features"])
    assert json.loads(row.explanation_json) == json.loads(json.dumps(expected))


def test_an_unflagged_row_gets_scores_and_no_explanation(engine, trained):
    _, normal, _ = trained
    assert not _score_and_log(engine, normal)["flagged"]

    worker.drain(_engines(engine))

    row = _row("txn-normal")
    assert row.completion == "done"
    assert len(json.loads(row.scores_json)) == 2
    assert row.explanation_json is None


def test_the_row_is_completed_with_its_own_bundle(engine, trained):
    _, _, fraud = trained
    _score_and_log(engine, fraud, bundle_id="b1")

    class Spy(worker.BundleEngines):
        asked: list[str] = []

        def get(self, bundle_id: str) -> InferenceEngine:
            self.asked.append(bundle_id)
            return super().get(bundle_id)

    spy = Spy(tracks.active(), preloaded={"b1": engine, "b2": engine})
    worker.drain(spy)

    assert spy.asked == ["b1"]
    assert _row("txn-fraud").completion == "done"


def test_a_missing_bundle_ends_failed_with_its_reason(engine, trained):
    _, _, fraud = trained
    _score_and_log(engine, fraud, bundle_id="gone")

    worker.drain(worker.BundleEngines(tracks.active()))

    row = _row("txn-fraud")
    assert row.completion == "failed"
    assert "gone" in row.completion_error
    assert row.attempts == 3
    assert db.completion_summary()["pending"] == 0


def test_a_crashing_explainer_is_retried_then_recorded(engine, trained, monkeypatch):
    _, _, fraud = trained
    _score_and_log(engine, fraud)
    real = engine.explain
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("explainer crashed")
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "explain", flaky)
    worker.drain(_engines(engine))

    row = _row("txn-fraud")
    assert row.completion == "done" and row.explanation_json is not None
    assert row.attempts == 3


def test_an_explainer_that_always_fails_is_recorded_with_the_scores_it_had(engine, trained, monkeypatch):
    _, _, fraud = trained
    _score_and_log(engine, fraud)

    def broken(*args, **kwargs):
        raise RuntimeError("explainer crashed")

    monkeypatch.setattr(engine, "explain", broken)
    worker.drain(_engines(engine))

    row = _row("txn-fraud")
    assert row.completion == "failed"
    assert "explainer crashed" in row.completion_error
    assert {s["model_name"] for s in json.loads(row.scores_json)} == {"xgboost", "isolation_forest"}


def test_drain_stops_at_max_rows(engine, trained):
    _, normal, fraud = trained
    _score_and_log(engine, normal)
    _score_and_log(engine, fraud)

    assert worker.drain(_engines(engine), max_rows=1) == 1
    assert db.completion_summary()["pending"] == 1


def test_a_failing_challenger_still_leaves_the_alert_its_explanation(engine, trained, monkeypatch):
    _, _, fraud = trained
    _score_and_log(engine, fraud)

    def down(features):
        raise RuntimeError("challenger down")

    monkeypatch.setattr(engine, "challenger_scores", down)
    worker.drain(_engines(engine))

    row = _row("txn-fraud")
    assert row.completion == "failed" and "challenger down" in row.completion_error
    assert json.loads(row.explanation_json)["narrative"]
    assert [s["model_name"] for s in json.loads(row.scores_json)] == ["xgboost"]


def test_the_fingerprint_follows_the_models_on_disk(trained, tmp_path):
    import shutil

    model_dir, _, _ = trained
    copy = tmp_path / "models"
    shutil.copytree(model_dir, copy)
    before = InferenceEngine(copy).load().fingerprint
    assert before and InferenceEngine(copy).load().fingerprint == before

    thresholds = json.loads((copy / "thresholds.json").read_text(encoding="utf-8"))
    thresholds["xgboost"] = thresholds["xgboost"] * 0.9
    (copy / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
    assert InferenceEngine(copy).load().fingerprint != before


def test_a_row_is_not_explained_by_models_that_replaced_its_own(engine, trained, monkeypatch):
    _, _, fraud = trained
    _score_and_log(engine, fraud)
    assert _row("txn-fraud").model_fingerprint == engine.fingerprint

    # A retrain rewrote the directory: the engine in memory and the one on disk both differ.
    monkeypatch.setattr(engine, "fingerprint", "retrained")

    class Retrained(worker.BundleEngines):
        def load(self, bundle_id: str) -> InferenceEngine:
            return engine

    worker.drain(Retrained(tracks.active(), preloaded={"offline": engine}))

    row = _row("txn-fraud")
    assert row.completion == "failed" and "changed" in row.completion_error
    assert row.explanation_json is None


def test_a_stale_engine_in_memory_is_reloaded_when_the_disk_still_holds_the_rows_models(engine, trained):
    model_dir, _, fraud = trained
    _score_and_log(engine, fraud)
    stale = InferenceEngine(model_dir).load()
    stale.fingerprint = "from-before-a-restart"

    class Disk(worker.BundleEngines):
        def load(self, bundle_id: str) -> InferenceEngine:
            return engine

    worker.drain(Disk(tracks.active(), preloaded={"offline": stale}))
    row = _row("txn-fraud")
    assert row.completion == "done" and row.explanation_json is not None


def test_a_database_error_is_logged_without_its_sql_or_parameters(monkeypatch, caplog):
    import logging
    import threading

    from sqlalchemy.exc import OperationalError

    stop = threading.Event()

    def failing(engines):
        stop.set()
        raise OperationalError("UPDATE transaction_log SET x WHERE card_id = %(c)s", {"c": "CARD_SECRET_42"},
                               Exception("server closed the connection"))

    monkeypatch.setattr(worker, "drain", failing)
    with caplog.at_level(logging.ERROR, logger="prism.worker"):
        worker.run(None, stop)
    assert "OperationalError" in caplog.text
    assert "CARD_SECRET_42" not in caplog.text and "transaction_log" not in caplog.text

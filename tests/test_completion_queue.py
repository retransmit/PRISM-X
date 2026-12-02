"""The audit log as its own work queue: rows start pending, workers lease them, a dead
worker's lease runs out, a row is finished once, and a verdict and its label share one
commit."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

import pytest

from prism.api import db

T0 = datetime(2026, 11, 30, 6, 0, tzinfo=timezone.utc)
CHAMPION = {"model_name": "xgboost", "risk_score": 0.9, "threshold": 0.5, "flagged": True}


@pytest.fixture
def audit(audit_url):
    db.init_db(audit_url)
    yield audit_url
    db.dispose()


def _log(transaction_id: str, *, received_at: datetime = T0, flagged: bool = True, bundle_id: str | None = "offline"):
    db.log_transaction(
        transaction_id=transaction_id,
        features={"Amount": 10.0, "Time": 1.0},
        primary_model="xgboost",
        risk_score=0.9 if flagged else 0.1,
        flagged=flagged,
        latency_ms=5.0,
        scores=[CHAMPION],
        received_at=received_at,
        request={"Amount": 10.0, "Time": 1.0, "transaction_id": transaction_id, "merchant": "M1"},
        bundle_id=bundle_id,
    )


def _row(transaction_id: str) -> db.TransactionLog:
    return db.find_transaction(transaction_id)


def test_a_logged_payment_is_pending_with_the_champions_score_only(audit):
    _log("txn-1")
    row = _row("txn-1")
    assert row.completion == "pending"
    assert row.attempts == 0
    assert row.explanation_json is None
    assert db.json.loads(row.scores_json) == [CHAMPION]


def test_a_claim_leases_rows_oldest_first(audit):
    for i in (1, 2, 3):
        _log(f"txn-{i}")

    first = db.claim_pending(2, 30, now=T0)
    assert [r.transaction_id for r in first] == ["txn-1", "txn-2"]
    assert all(r.attempts == 0 for r in first), "a lease alone is not an attempt"
    assert first[0].request["merchant"] == "M1" and first[0].bundle_id == "offline"
    assert first[0].scores == [CHAMPION] and first[0].flagged

    assert [r.transaction_id for r in db.claim_pending(2, 30, now=T0)] == ["txn-3"]
    assert db.claim_pending(2, 30, now=T0) == []


def test_an_expired_lease_is_claimed_again(audit):
    _log("txn-1")
    db.claim_pending(1, 30, now=T0)
    assert db.start_attempt("txn-1") == 1

    assert db.claim_pending(1, 30, now=T0 + timedelta(seconds=10)) == []
    again = db.claim_pending(1, 30, now=T0 + timedelta(seconds=31))
    assert [r.transaction_id for r in again] == ["txn-1"]
    assert again[0].attempts == 1


def test_a_batch_lease_charges_only_the_rows_work_started_on(audit):
    for i in (1, 2, 3):
        _log(f"txn-{i}")
    db.claim_pending(3, 30, now=T0)
    db.start_attempt("txn-1")
    # The worker dies here; its lease on all three runs out.

    again = {r.transaction_id: r.attempts for r in db.claim_pending(3, 30, now=T0 + timedelta(seconds=31))}
    assert again == {"txn-1": 1, "txn-2": 0, "txn-3": 0}


def test_a_row_whose_work_never_finishes_ends_failed(audit):
    _log("txn-1")
    moment = T0
    for _ in range(3):
        assert [r.transaction_id for r in db.claim_pending(1, 30, now=moment, max_attempts=3)] == ["txn-1"]
        db.start_attempt("txn-1")
        moment += timedelta(seconds=31)  # the worker died or hung; the lease runs out

    assert db.claim_pending(1, 30, now=moment, max_attempts=3) == []
    row = _row("txn-1")
    assert row.completion == "failed"
    assert "started 3 times" in row.completion_error


def test_a_row_logged_before_bundles_were_recorded_reads_as_offline(audit):
    _log("txn-1", bundle_id=None)
    assert db.claim_pending(1, 30, now=T0)[0].bundle_id == "offline"


def test_finish_applies_once(audit):
    _log("txn-1")
    db.claim_pending(1, 30, now=T0)
    explanation = {"model_name": "xgboost", "top_features": []}

    assert db.finish_row("txn-1", [CHAMPION, {"model_name": "isolation_forest"}], explanation) is True
    assert db.finish_row("txn-1", [CHAMPION], None) is False

    row = _row("txn-1")
    assert row.completion == "done"
    assert row.claimed_until is None and row.completed_at is not None
    assert db.json.loads(row.explanation_json) == explanation
    assert len(db.json.loads(row.scores_json)) == 2


def test_a_failed_finish_keeps_the_reason(audit):
    _log("txn-1")
    assert db.finish_row("txn-1", [CHAMPION], None, error="bundle gone")
    row = _row("txn-1")
    assert row.completion == "failed"
    assert row.completion_error == "bundle gone"


def test_a_released_row_is_pending_again_with_its_error(audit):
    _log("txn-1")
    db.claim_pending(1, 30, now=T0)
    db.release_row("txn-1", "explainer crashed")

    row = _row("txn-1")
    assert row.completion == "pending" and row.claimed_until is None
    assert row.completion_error == "explainer crashed"
    assert [r.transaction_id for r in db.claim_pending(1, 30, now=T0)] == ["txn-1"]


def test_two_workers_never_claim_the_same_row(postgres_url):
    db.init_db(postgres_url)
    try:
        for i in range(200):
            _log(f"txn-{i:03d}")
        claimed: list[list[str]] = [[], []]

        def work(index: int) -> None:
            while batch := db.claim_pending(10, 300):
                claimed[index].extend(r.transaction_id for r in batch)

        threads = [threading.Thread(target=work, args=(i,)) for i in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        everything = claimed[0] + claimed[1]
        assert len(everything) == 200
        assert len(set(everything)) == 200
    finally:
        db.dispose()


def test_a_verdict_and_its_label_share_one_commit(audit, monkeypatch):
    _log("txn-1")

    class Refused(RuntimeError):
        pass

    def refuse(*args, **kwargs):
        raise Refused("the label could not be written")

    monkeypatch.setattr(db, "Label", refuse)
    with pytest.raises(Refused):
        db.record_decision(transaction_id="txn-1", actor="analyst", verdict="fraud", note=None, label_known_at=5.0)

    monkeypatch.undo()
    assert db.latest_decisions(["txn-1"]) == {}


def test_a_verdict_brings_its_label(audit):
    _log("txn-1")
    stored = db.record_decision(transaction_id="txn-1", actor="customer", verdict="legitimate", note=None, label_known_at=7.0)
    assert stored is not None
    assert db.known_labels(10.0) == {"txn-1": 0}
    assert db.label_counts() == {"customer": 1}


def test_the_summary_counts_pending_failed_the_oldest_age_and_the_answer_to_done_time(audit):
    _log("txn-1", received_at=T0)
    _log("txn-2", received_at=T0 + timedelta(seconds=10))
    _log("txn-3", received_at=T0 + timedelta(seconds=20))
    _log("txn-4", received_at=T0 + timedelta(seconds=30))
    db.finish_row("txn-3", [CHAMPION], None, completed_at=T0 + timedelta(seconds=22))
    db.finish_row("txn-4", [CHAMPION], None, error="bundle gone", completed_at=T0 + timedelta(seconds=31))

    summary = db.completion_summary(now=T0 + timedelta(seconds=60))
    assert summary["pending"] == 2
    assert summary["failed"] == 1
    assert summary["oldest_pending_seconds"] == pytest.approx(60.0)
    assert summary["answer_to_done_p99_seconds"] == pytest.approx(2.0)


def test_an_empty_log_has_an_empty_summary(audit):
    assert db.completion_summary() == {
        "pending": 0, "done": 0, "failed": 0, "oldest_pending_seconds": None, "answer_to_done_p99_seconds": None,
    }


def test_recent_lists_the_failed_rows(audit):
    _log("txn-1")
    _log("txn-2")
    db.finish_row("txn-2", [CHAMPION], None, error="bundle gone")
    assert [r.transaction_id for r in db.recent(completion="failed")] == ["txn-2"]
    assert [r.transaction_id for r in db.recent(completion="pending")] == ["txn-1"]

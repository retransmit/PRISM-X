"""Check a running stack end to end, through the dashboard's /api as a browser would:

- the service is ready and serves a track;
- a payment scored with the scorer token is answered;
- the worker finishes its row (the other models' scores, and the explanation if flagged);
- the viewer token reads it back;
- a request without a token is refused.

    python deploy/smoke.py http://localhost:8080 secrets

Exits non-zero, naming the step, on the first failure. Covers the ULB track (the compose
file's default), whose request is the 30 anonymised inputs.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

import httpx


def _token(secrets_dir: Path, role: str) -> str:
    return (secrets_dir / f"{role}.txt").read_text(encoding="utf-8").strip()


def _fail(step: str, detail: object) -> None:
    raise SystemExit(f"FAILED at {step}: {detail}")


def main() -> None:
    base, secrets_dir = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    scorer = {"Authorization": f"Bearer {_token(secrets_dir, 'scorer')}"}
    viewer = {"Authorization": f"Bearer {_token(secrets_dir, 'viewer')}"}
    report: dict[str, object] = {}
    with httpx.Client(base_url=base, timeout=30.0) as client:
        health = client.get("/api/v1/health").json()
        if health.get("status") != "ready":
            _fail("health", health)
        report["track"] = health["track"]
        report["models"] = health["models"]
        if health["track"] != "ulb":
            _fail("track", f"the smoke payment is a ULB row; this service serves {health['track']}")

        refused = client.get("/api/v1/stats")
        if refused.status_code != 401:
            _fail("refusal without a token", refused.status_code)
        report["no_token"] = refused.status_code

        transaction_id = f"smoke-{uuid.uuid4().hex[:8]}"
        payload = {"Time": 1000.0, "Amount": 129.5, **{f"V{i}": 0.0 for i in range(1, 29)}}
        started = time.perf_counter()
        answer = client.post("/api/v1/predict", json={**payload, "transaction_id": transaction_id}, headers=scorer)
        if answer.status_code != 200:
            _fail("predict", answer.text)
        report["answer_ms"] = round((time.perf_counter() - started) * 1000, 1)
        report["flagged"] = answer.json()["flagged"]

        deadline = time.monotonic() + 60
        row: dict = {}
        while time.monotonic() < deadline:
            rows = client.get("/api/v1/transactions?limit=20", headers=viewer).json()
            row = next((r for r in rows if r["transaction_id"] == transaction_id), {})
            if row.get("completion") in ("done", "failed"):
                break
            time.sleep(0.5)
        if row.get("completion") != "done":
            _fail("worker", row or "the row never appeared")
        report["worker_scores"] = sorted(s["model_name"] for s in row["scores"])
        report["completion"] = row["completion"]

    print(json.dumps(report, indent=2))
    print("SMOKE PASSED")


if __name__ == "__main__":
    main()

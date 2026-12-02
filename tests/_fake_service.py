"""A stand-in service for the HTTP latency measurement's subprocess mode:
answers at once and lingers afterwards, like the real service does."""

from __future__ import annotations

import time

import os

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI()


class Row(BaseModel):
    i: int


def _linger(i: int) -> None:
    time.sleep(0.2)


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ready"}


@app.post("/api/v1/predict")
def predict(body: Row, background: BackgroundTasks, authorization: str | None = Header(default=None)) -> dict:
    required = os.environ.get("PRISM_FAKE_REQUIRED_TOKEN")
    if required and authorization != f"Bearer {required}":
        raise HTTPException(status_code=401, detail="no scorer token")
    background.add_task(_linger, body.i)
    return {"flagged": body.i % 2 == 0}

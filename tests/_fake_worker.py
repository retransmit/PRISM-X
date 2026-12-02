"""A stand-in worker for the HTTP latency measurement: writes a heartbeat to the file
PRISM_FAKE_WORKER_FILE names until it is stopped."""

from __future__ import annotations

import os
import time
from pathlib import Path

if __name__ == "__main__":
    beat = Path(os.environ["PRISM_FAKE_WORKER_FILE"])
    while True:
        beat.write_text(str(time.time()), encoding="utf-8")
        time.sleep(0.05)

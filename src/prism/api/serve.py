"""Run the service as deployed: ``prism-serve``.

Starts uvicorn with ``api.processes`` worker processes on ``api.host``:``api.port``, so a
container is configured by its settings (PRISM__API__PROCESSES and friends) rather than a
command line.
"""

from __future__ import annotations

import os
import tempfile

import uvicorn

from prism import config, logs


def main() -> None:
    processes = int(config.get("api.processes"))
    # Several processes: prometheus_client sums their counters through files in this
    # directory, which must exist (empty) before the processes start.
    if processes > 1 and not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = tempfile.mkdtemp(prefix="prism-metrics-")
    uvicorn.run(
        "prism.api.main:app",
        host=str(config.get("api.host")),
        port=int(config.get("api.port")),
        workers=processes,
        proxy_headers=True,
        forwarded_allow_ips=str(config.get("api.forwarded_allow_ips")),
        timeout_keep_alive=int(config.get("api.keep_alive_seconds")),
        log_config=logs.uvicorn_log_config(),
    )


if __name__ == "__main__":
    main()

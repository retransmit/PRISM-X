"""Write the secrets the compose file mounts: the Postgres password, the database URL that
uses it, and one long random token per role. Refuses to overwrite an existing file, so a
running deployment's secrets are never replaced by accident.

    python deploy/make_secrets.py [--dir secrets]
"""

from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path

ROLES = ("scorer", "viewer", "analyst", "customer", "label_feed", "monitor")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default="secrets", help="where to write them (default: secrets)")
    out = Path(parser.parse_args().dir)
    out.mkdir(parents=True, exist_ok=True)
    # The directory keeps other people on the host out; the files must be readable by the
    # containers' own user (uid 10001), because compose mounts each file as it is on the host.
    os.chmod(out, 0o700)
    password = secrets.token_urlsafe(24)
    files = {
        "postgres_password": password,
        "database_url": f"postgresql+psycopg://prism:{password}@db:5432/prism",
        **{role: secrets.token_urlsafe(32) for role in ROLES},
    }
    existing = [name for name in files if (out / f"{name}.txt").exists()]
    if existing:
        raise SystemExit(f"{out} already holds {', '.join(existing)}; remove them first to make new ones.")
    for name, value in files.items():
        path = out / f"{name}.txt"
        # Bytes, so a Windows host writes a Unix newline too: Postgres strips only "\n".
        path.write_bytes((value + "\n").encode("utf-8"))
        os.chmod(path, 0o644)
    print(f"Wrote {len(files)} secrets to {out}/ (keep them out of version control).")


if __name__ == "__main__":
    main()

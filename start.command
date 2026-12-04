#!/usr/bin/env sh
# One-click start on macOS: double-click this file in Finder. See start.py.
cd "$(dirname "$0")" || exit 1
exec ./start.sh "$@"

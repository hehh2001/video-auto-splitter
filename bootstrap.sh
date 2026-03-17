#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${1:-/data/video-auto-splitter/app}"
RUNTIME_ROOT="${2:-/data/video-auto-splitter}"

mkdir -p "$APP_DIR" "$RUNTIME_ROOT"/{incoming,working,done,failed,output,metadata}

python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/python" -m pip install -U pip
"$APP_DIR/.venv/bin/python" -m pip install -r "$APP_DIR/requirements.txt"

cat <<EOF
Bootstrap completed.

App dir:
  $APP_DIR

Runtime dirs:
  $RUNTIME_ROOT/incoming
  $RUNTIME_ROOT/working
  $RUNTIME_ROOT/done
  $RUNTIME_ROOT/failed
  $RUNTIME_ROOT/output
  $RUNTIME_ROOT/metadata

Next:
  1. Put programs.csv and performers.csv into $RUNTIME_ROOT/metadata if available
  2. Copy systemd/video-auto-splitter-ingest.service to /etc/systemd/system/
  3. Adjust paths in the service file if needed
  4. Run:
     sudo systemctl daemon-reload
     sudo systemctl enable --now video-auto-splitter-ingest.service
EOF

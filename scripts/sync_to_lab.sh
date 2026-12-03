#!/usr/bin/env bash
# Copy the working tree to the lab machine (~/ece147a/emg2qwerty), leaving the
# remote data symlink, logs and installed egg-info alone. Records the code state
# in REVISION, which every queued run copies into its log folder.
# Usage: bash scripts/sync_to_lab.sh   (HOST defaults to the `lab` ssh alias)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${HOST:-lab}"

{
  date -u +%FT%TZ
  git -C "$REPO" rev-parse --short HEAD
  git -C "$REPO" status --short
  git -C "$REPO" diff HEAD | shasum | cut -c1-12
} > "$REPO/REVISION"

rsync -az \
  --exclude .git --exclude /data --exclude /logs --exclude __pycache__ \
  --exclude '*.egg-info' --exclude /jobs/e1_final.txt --exclude /jobs/e1_selection.json --exclude 'models/*.ckpt' --exclude 'models/personalized-*' \
  "$REPO/" "$HOST:ece147a/emg2qwerty/"
echo "synced $(head -2 "$REPO/REVISION" | tr '\n' ' ')to $HOST"

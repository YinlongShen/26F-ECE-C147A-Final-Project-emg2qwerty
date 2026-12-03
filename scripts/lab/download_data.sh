#!/usr/bin/env bash
# Download subject 89335547's 18 session files (~4.7 GB) from the course Box folder.
# Usage: bash scripts/lab/download_data.sh [DEST_DIR]   (default: ~/ece147a/data)
# Each file goes to <name>.part first and is renamed only once its size matches the listing.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HOME/ece147a/data}"
SHARED=3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg
mkdir -p "$DEST"

fail=0
while IFS=$'\t' read -r fid size name; do
  [[ -z "$fid" || "$fid" == \#* ]] && continue
  out="$DEST/$name"
  if [[ -f "$out" && "$(stat -c %s "$out")" == "$size" ]]; then
    echo "skip  $name"
    continue
  fi
  ok=0
  for attempt in 1 2 3 4 5; do
    rm -f "$out.part"
    if curl -sSL --retry 3 --connect-timeout 30 -o "$out.part" \
        "https://ucla.app.box.com/index.php?rm=box_download_shared_file&shared_name=${SHARED}&file_id=${fid}" \
       && [[ "$(stat -c %s "$out.part")" == "$size" ]]; then
      mv "$out.part" "$out"
      ok=1
      break
    fi
    echo "retry $attempt $name (got $(stat -c %s "$out.part" 2>/dev/null || echo 0) of $size bytes)"
    sleep $((attempt * 10))
  done
  if [[ $ok == 1 ]]; then echo "done  $name"; else echo "FAIL  $name"; fail=1; fi
done < "$HERE/sessions_89335547.tsv"

echo "finished, fail=$fail"
exit $fail

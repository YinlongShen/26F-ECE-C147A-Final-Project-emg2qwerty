#!/usr/bin/env bash
# Build the keystroke-domain 6-gram LMs (clean and typing-aware) on the lab machine.
# Usage (repo root): bash scripts/lm/build_typing_lm.sh [N_UNITS]
set -euo pipefail
ROOT="$HOME/ece147a"
OUT="$ROOT/lm"
KENLM="$ROOT/tools/kenlm-master/build/bin"
PY="$ROOT/env/bin/python"
UNITS="${1:-2000000}"

mkdir -p "$OUT/tmp"
"$PY" scripts/lm/build_typing_corpus.py \
  --wikitext "$ROOT/corpora/wikitext-103-raw/wiki.train.raw" --out "$OUT" --units "$UNITS"

for name in clean typing; do
  "$KENLM/lmplz" -o 6 --discount_fallback -S 20% -T "$OUT/tmp" < "$OUT/$name.txt" > "$OUT/$name-6gram.arpa"
  "$KENLM/build_binary" "$OUT/$name-6gram.arpa" "$OUT/$name-6gram.bin"
  ls -la "$OUT/$name-6gram.bin"
done
echo "TYPING_LM_DONE"

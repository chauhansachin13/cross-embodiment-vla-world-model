#!/usr/bin/env bash
# Unpack a log bundle printed by scripts/collect_logs.py into results/, after checking its SHA-256.
#
# Usage: scripts/unpack_bundle.sh <file with the bundle text>
# The file may contain other text around the bundle; only the lines from
# "===== BEGIN LOG BUNDLE" to "===== END LOG BUNDLE" are used. Nothing is written to results/
# unless the decoded archive has the size and SHA-256 given on the BEGIN line and every path in
# it stays inside results/.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="${1:?usage: scripts/unpack_bundle.sh <file with the bundle text>}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

begin="$(grep -m1 '^===== BEGIN LOG BUNDLE ' "$RAW" || true)"
[ -n "$begin" ] || { echo "no BEGIN LOG BUNDLE line in $RAW" >&2; exit 1; }
expected_sha="$(printf '%s\n' "$begin" | sed -E 's/.* sha256=([0-9a-f]{64}) .*/\1/')"
expected_bytes="$(printf '%s\n' "$begin" | sed -E 's/.* bytes=([0-9]+) .*/\1/')"

sed -n '/^===== BEGIN LOG BUNDLE /,/^===== END LOG BUNDLE /p' "$RAW" | sed '1d;$d' | tr -d ' \r\t' > "$WORK/bundle.b64"
base64 -d < "$WORK/bundle.b64" > "$WORK/bundle.tgz"

actual_sha="$(shasum -a 256 "$WORK/bundle.tgz" | cut -d' ' -f1)"
actual_bytes="$(wc -c < "$WORK/bundle.tgz" | tr -d ' ')"
echo "expected sha256 $expected_sha, $expected_bytes bytes"
echo "decoded  sha256 $actual_sha, $actual_bytes bytes"
[ "$actual_sha" = "$expected_sha" ] && [ "$actual_bytes" = "$expected_bytes" ] \
  || { echo "checksum or size mismatch: nothing unpacked" >&2; exit 1; }

tar -tzf "$WORK/bundle.tgz" > "$WORK/paths.txt"
if grep -Eq '^/|(^|/)\.\.(/|$)' "$WORK/paths.txt"; then
  echo "archive has a path outside results/: nothing unpacked" >&2
  exit 1
fi
mkdir -p "$REPO_DIR/results"
tar -xzf "$WORK/bundle.tgz" -C "$REPO_DIR/results"
echo "unpacked into $REPO_DIR/results:"
sed 's/^/  /' "$WORK/paths.txt"

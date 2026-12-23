#!/usr/bin/env bash
# Copy the two secret files to the server and prove that they arrived.
# Their contents are never printed.
set -euo pipefail

readonly HERE="$(cd "$(dirname "$0")" && pwd)"
readonly FROM="${SECRETS_FROM:-$(dirname "$HERE")}"
readonly APP_DIR="${APP_DIR:-/opt/gyaan-sarthi}"

for file in .env.production secrets/firebase-admin.json; do
  [[ -s "$FROM/$file" ]] || { echo "FAILED: $FROM/$file is missing or empty." >&2; exit 1; }
  expected="$(shasum -a 256 < "$FROM/$file" | cut -d' ' -f1)"
  # Write beside the target, then rename, so a dropped connection cannot leave
  # half a file in place of a good one.
  arrived="$("$HERE/vm.sh" "set -e; umask 077; mkdir -p '$APP_DIR/$(dirname "$file")'; cat > '$APP_DIR/$file.new'; mv '$APP_DIR/$file.new' '$APP_DIR/$file'; sha256sum < '$APP_DIR/$file' | cut -d' ' -f1" < "$FROM/$file")" \
    || { echo "FAILED: $file was not copied." >&2; exit 1; }
  [[ "$arrived" == "$expected" ]] || { echo "FAILED: $file changed on the way." >&2; exit 1; }
  echo "SAVED: $file"
done

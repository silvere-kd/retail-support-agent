#!/usr/bin/env bash
# Fetch the tau2-bench retail domain into data/.
#
# Pinned to one commit and checked by sha256, so the order records cannot
# change under the tests. Bump COMMIT and the three digests together.
set -euo pipefail

COMMIT="baea2cf780a4318cbd0385ce2dbd345b658968b0"   # 2026-12-17
BASE="https://raw.githubusercontent.com/sierra-research/tau2-bench/${COMMIT}"
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/retail"

mkdir -p "$DEST"

# Clear any partial download left by an earlier interrupted run.
shopt -s nullglob
trap 'rm -f "${DEST}"/*.part' EXIT

fetch() {
    local remote="$1"
    local name="$2"
    local expected="$3"
    local target="${DEST}/${name}"
    # Download beside the target, not onto it: an interrupted curl dies under
    # set -e before the checksum runs, and must not leave a partial file where
    # the importer would read it.
    local partial="${target}.part"

    printf '  %-22s ' "$name"
    curl -fsSL "${BASE}/${remote}" -o "$partial"

    local actual
    actual="$(sha256sum "$partial" | cut -d' ' -f1)"
    if [ "$actual" != "$expected" ]; then
        printf 'CHECKSUM MISMATCH\n'
        printf '    expected %s\n    actual   %s\n' "$expected" "$actual" >&2
        rm -f "$partial"
        exit 1
    fi
    mv "$partial" "$target"
    printf 'ok (%s bytes)\n' "$(wc -c < "$target")"
}

echo "tau2-bench @ ${COMMIT:0:12} -> ${DEST}"
fetch data/tau2/domains/retail/db.json   db.json \
    413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765
fetch data/tau2/domains/retail/policy.md policy.md \
    2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467
# The MIT licence travels with the data it covers.
fetch LICENSE                            LICENSE-tau2-bench \
    e67c5aa0074dfcaefd3c3a1aedb94cb539234aecd15d5a972574e3200e6252fe

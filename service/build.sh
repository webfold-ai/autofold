#!/bin/sh
set -eu
cd "$(dirname "$0")"
CARGO=${CARGO:-cargo}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/target"}
"$CARGO" build --locked --release --bin autofold-api
mkdir -p build
cp "$CARGO_TARGET_DIR/release/autofold-api" build/autofold-api
sha256sum build/autofold-api

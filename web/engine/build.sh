#!/usr/bin/env bash
# Build the site's WebAssembly engine (a WASI preview1 command) into engine/dist/,
# where src/build.ts picks it up and content-hashes it.
#
#   TARGET_DIR=<dir>  cargo's target directory (default engine/target)
#   NATIVE=1          also build a native binary, for src/oracle/parity.ts
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
toolchain="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$here/../../rust-toolchain.toml")"
target="${TARGET_DIR:-$here/target}"
# The build runs from another directory (see below), so a relative path is made absolute first.
mkdir -p "$target"
target="$(cd "$target" && pwd)"
dist="$here/dist"
rustup target list --installed --toolchain "$toolchain" | grep -qx wasm32-wasip1 ||
  rustup target add wasm32-wasip1 --toolchain "$toolchain"

build() {
  local cmd=(cargo build --manifest-path "$here/Cargo.toml" --target-dir "$target" --release "$@")
  if command -v rch >/dev/null 2>&1; then
    # The wasm target is installed on this machine, not on the rch workers. rch builds a
    # project outside its canonical root on the local lane, so run from a neutral directory.
    (cd "${TMPDIR:-/tmp}" && RUSTUP_TOOLCHAIN="$toolchain" rch exec -- "${cmd[@]}")
  else
    RUSTUP_TOOLCHAIN="$toolchain" "${cmd[@]}"
  fi
}

build --target wasm32-wasip1
[ "${NATIVE:-0}" = 1 ] && build
mkdir -p "$dist"
built="$target/wasm32-wasip1/release/fnp-web.wasm"
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -Oz --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int \
    --enable-mutable-globals "$built" -o "$dist/fnp-web.wasm"
else
  cp "$built" "$dist/fnp-web.wasm"
fi
printf 'fnp-web.wasm %8d bytes\n' "$(wc -c <"$dist/fnp-web.wasm")"

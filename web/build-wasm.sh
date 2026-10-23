#!/bin/sh
# Compiles guesser-wasm/ (Rust) to WebAssembly and writes it into guesser-wasm.js (base64), which guesser.js imports.
# Needs the wasm32 target: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")/guesser-wasm"
cargo build --release --quiet
wasm=target/wasm32-unknown-unknown/release/guesser_wasm.wasm
printf '// Built from guesser-wasm/ by build-wasm.sh; do not edit.\nexport const GUESSER_WASM = "%s";\n' "$(base64 -w0 "$wasm")" > ../guesser-wasm.js
echo "wrote guesser-wasm.js ($(wc -c < "$wasm") bytes of WebAssembly)"

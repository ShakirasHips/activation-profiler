#!/bin/sh
# Compiles guesser-wasm/ (Rust) to WebAssembly and writes it into guesser-wasm.js (base64), which guesser.js and the
# chat import; and, where the nightly toolchain is installed, the threaded build into guesser-wasm-mt.js, which the
# chat uses when the page is cross-origin isolated (atomics and a shared memory, so the standard library is rebuilt
# with them: rustup toolchain install nightly --component rust-src --target wasm32-unknown-unknown).
# Needs the wasm32 target: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")/guesser-wasm"
cargo build --release --quiet
wasm=target/wasm32-unknown-unknown/release/guesser_wasm.wasm
printf '// Built from guesser-wasm/ by build-wasm.sh; do not edit.\nexport const GUESSER_WASM = "%s";\n' "$(base64 -w0 "$wasm")" > ../guesser-wasm.js
echo "wrote guesser-wasm.js ($(wc -c < "$wasm") bytes of WebAssembly)"
if rustc +nightly --version > /dev/null 2>&1; then
  RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 -C link-arg=--shared-memory -C link-arg=--import-memory \
-C link-arg=--max-memory=2147483648 -C link-arg=--export=__stack_pointer" \
    cargo +nightly build --release --quiet -Z build-std=std,panic_abort --target wasm32-unknown-unknown --target-dir target-mt
  wasm=target-mt/wasm32-unknown-unknown/release/guesser_wasm.wasm
  printf '// Built from guesser-wasm/ by build-wasm.sh (threaded: atomics, shared memory); do not edit.\nexport const GUESSER_WASM_MT = "%s";\n' "$(base64 -w0 "$wasm")" > ../guesser-wasm-mt.js
  echo "wrote guesser-wasm-mt.js ($(wc -c < "$wasm") bytes of WebAssembly)"
else
  echo "no nightly toolchain: guesser-wasm-mt.js left as it is"
fi

#!/bin/sh
# Compiles guesser-wasm/ (Rust) to WebAssembly and writes it into guesser-wasm.js (base64), which guesser.js and the
# chat import; and, where the nightly toolchain is installed, the threaded build into guesser-wasm-mt.js, which the
# chat uses when the page is cross-origin isolated (atomics and a shared memory, so the standard library is rebuilt
# with them: rustup toolchain install nightly --component rust-src --target wasm32-unknown-unknown). Each also with
# relaxed SIMD (guesser-wasm-rx.js, guesser-wasm-mt-rx.js: Qwen3.5's products take their inputs at 8 bits with the
# i8 dot product), which the chat uses where the browser has it.
# Needs the wasm32 target: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")/guesser-wasm"
out() { # out <wasm> <file> <export name> <what>
  printf '// Built from guesser-wasm/ by build-wasm.sh%s; do not edit.\nexport const %s = "%s";\n' "$4" "$3" "$(base64 -w0 "$1")" > "../$2"
  echo "wrote $2 ($(wc -c < "$1") bytes of WebAssembly)"
}
cargo build --release --quiet
out target/wasm32-unknown-unknown/release/guesser_wasm.wasm guesser-wasm.js GUESSER_WASM ''
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release --quiet --target-dir target-rx
out target-rx/wasm32-unknown-unknown/release/guesser_wasm.wasm guesser-wasm-rx.js GUESSER_WASM_RX ' (relaxed SIMD)'
if rustc +nightly --version > /dev/null 2>&1; then
  MT="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 -C link-arg=--shared-memory -C link-arg=--import-memory \
-C link-arg=--max-memory=4294967296 -C link-arg=--export=__stack_pointer"
  RUSTFLAGS="$MT" cargo +nightly build --release --quiet -Z build-std=std,panic_abort --target wasm32-unknown-unknown --target-dir target-mt
  out target-mt/wasm32-unknown-unknown/release/guesser_wasm.wasm guesser-wasm-mt.js GUESSER_WASM_MT ' (threaded: atomics, shared memory)'
  RUSTFLAGS="$MT -C target-feature=+relaxed-simd" cargo +nightly build --release --quiet -Z build-std=std,panic_abort --target wasm32-unknown-unknown --target-dir target-mt-rx
  out target-mt-rx/wasm32-unknown-unknown/release/guesser_wasm.wasm guesser-wasm-mt-rx.js GUESSER_WASM_MT_RX ' (threaded: atomics, shared memory; relaxed SIMD)'
else
  echo "no nightly toolchain: guesser-wasm-mt.js and guesser-wasm-mt-rx.js left as they are"
fi

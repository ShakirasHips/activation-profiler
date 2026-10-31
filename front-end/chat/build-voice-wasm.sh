#!/bin/sh
# Compiles voice-wasm/ (Rust) to WebAssembly and writes it into voice-wasm.js (base64), which voice-tts.js imports;
# and, where the nightly toolchain is installed, the threaded build into voice-wasm-mt.js, which the speech
# recogniser uses when the page is cross-origin isolated (see ../guesser/build-wasm.sh for the toolchain).
# Needs the wasm32 target: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")/voice-wasm"
cargo build --release --quiet
wasm=target/wasm32-unknown-unknown/release/voice_wasm.wasm
printf '// Built from voice-wasm/ by build-voice-wasm.sh; do not edit.\nexport const VOICE_WASM = "%s";\n' "$(base64 -w0 "$wasm")" > ../voice-wasm.js
echo "wrote voice-wasm.js ($(wc -c < "$wasm") bytes of WebAssembly)"
if rustc +nightly --version > /dev/null 2>&1; then
  RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 -C link-arg=--shared-memory -C link-arg=--import-memory \
-C link-arg=--max-memory=2147483648 -C link-arg=--export=__stack_pointer" \
    cargo +nightly build --release --quiet -Z build-std=std,panic_abort --target wasm32-unknown-unknown --target-dir target-mt
  wasm=target-mt/wasm32-unknown-unknown/release/voice_wasm.wasm
  printf '// Built from voice-wasm/ by build-voice-wasm.sh (threaded: atomics, shared memory); do not edit.\nexport const VOICE_WASM_MT = "%s";\n' "$(base64 -w0 "$wasm")" > ../voice-wasm-mt.js
  echo "wrote voice-wasm-mt.js ($(wc -c < "$wasm") bytes of WebAssembly)"
else
  echo "no nightly toolchain: voice-wasm-mt.js left as it is"
fi

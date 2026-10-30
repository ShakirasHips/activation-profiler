#!/bin/sh
# Compiles voice-wasm/ (Rust) to WebAssembly and writes it into voice-wasm.js (base64), which voice-tts.js imports.
# Needs the wasm32 target: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")/voice-wasm"
cargo build --release --quiet
wasm=target/wasm32-unknown-unknown/release/voice_wasm.wasm
printf '// Built from voice-wasm/ by build-voice-wasm.sh; do not edit.\nexport const VOICE_WASM = "%s";\n' "$(base64 -w0 "$wasm")" > ../voice-wasm.js
echo "wrote voice-wasm.js ($(wc -c < "$wasm") bytes of WebAssembly)"

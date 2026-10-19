#!/bin/sh
# Compiles matvec.c to WebAssembly and writes it into matvec-wasm.js (base64), which guesser.js imports.
# Needs clang with the wasm32 target and wasm-ld (lld).
set -e
cd "$(dirname "$0")"
clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry -Wl,--import-memory -Wl,-z,stack-size=65536 -Wl,--stack-first -o matvec.wasm matvec.c
printf '// Built from matvec.c by build-matvec.sh; do not edit.\nexport const MATVEC_WASM = "%s";\n' "$(base64 -w0 matvec.wasm)" > matvec-wasm.js
rm matvec.wasm
echo "wrote matvec-wasm.js"

#!/bin/sh
# Builds the router's Lambda function for arm64 (a static musl binary named bootstrap, as the provided.al2023
# runtime wants) and zips it with the published router (router.json and the centroids; the function needs nothing
# else) into back-end/router-lambda/function.zip. Needs `rustup target add aarch64-unknown-linux-musl`; Rust's own
# linker does the rest.
#
#   sh back-end/router-lambda/build.sh [runs/site]
set -eu
cd "$(dirname "$0")"
SITE=$(cd "../../${1:-runs/site}" && pwd)
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld cargo build --release --target aarch64-unknown-linux-musl
TMP=$(mktemp -d)
cp target/aarch64-unknown-linux-musl/release/bootstrap "$TMP/"
mkdir "$TMP/router"
cp "$SITE/router/router.json" "$SITE/router/router.safetensors" "$TMP/router/"
rm -f function.zip
(cd "$TMP" && python3 -I -c "
import zipfile, os
with zipfile.ZipFile('code.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ['bootstrap', 'router/router.json', 'router/router.safetensors']:
        i = zipfile.ZipInfo(f, (2026, 1, 1, 0, 0, 0))
        i.external_attr = (0o755 if f == 'bootstrap' else 0o644) << 16
        i.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(i, open(f, 'rb').read())
")
mv "$TMP/code.zip" function.zip
rm -rf "$TMP"
echo "Wrote back-end/router-lambda/function.zip ($(wc -c < function.zip) bytes)"

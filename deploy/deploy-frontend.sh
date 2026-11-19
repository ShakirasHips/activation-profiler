#!/bin/sh
# The site's pages: the chat (front-end/chat/chat.html, at the root), the packages page (/packages/), the About and
# 404 pages and the files browsers and bots ask for by name, built by Vite (front-end/vite.config.mjs) and uploaded
# to the site's bucket, then cleared from CloudFront. The stack, the router and the published data are
# deploy-backend.sh's: it makes the stack, so it runs first the first time. The pages embed each conversation
# themselves and send only the vectors to /route.
#
#   sh deploy/deploy-frontend.sh            # settings in deploy/site-env.sh
#
# Releases go through GitHub (.github/workflows/release-frontend.yml). Needs the AWS CLI, signed in, Node and
# brotli.
set -eu
cd "$(dirname "$0")/.."
. deploy/site-env.sh

BUCKET=$(output BucketName 2> /dev/null || true)
if [ -z "$BUCKET" ] || [ "$BUCKET" = None ]; then
  echo "No stack $STACK in $REGION: deploy the back end first (deploy/deploy-backend.sh makes it)." >&2
  exit 1
fi
URL=$(output Url)

# The pages, built by Vite (front-end/vite.config.mjs). Everything they load is in assets/, named by its contents,
# so kept for a year and uploaded once; binary files and WebAssembly brotli-compressed (CloudFront compresses neither
# binary types nor files over 10 MB, such as the voice runtime's 21.6 MB, 2.9 MB compressed).
# Assets go first, so no page names one that isn't there yet. The pages (404.html is what CloudFront answers for
# any address that has nothing) and the files bots and browsers ask for by name are checked on every load.
# (Without onnxruntime-node's CUDA binaries, which the site doesn't use: test.yml's Build step.)
(cd front-end && ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm ci --no-audit --no-fund > /dev/null && npm run build > /dev/null)
DIST=front-end/dist
type_of() {
  case "$1" in
    *.html) echo "text/html; charset=utf-8" ;;
    *.js|*.mjs) echo "text/javascript; charset=utf-8" ;;
    *.wasm) echo application/wasm ;;
    *.css) echo "text/css; charset=utf-8" ;;
    *.json) echo application/json ;;
    *.svg) echo image/svg+xml ;;
    *.png) echo image/png ;;
    *.ico) echo image/x-icon ;;
    *.xml) echo "application/xml; charset=utf-8" ;;
    *.woff2) echo font/woff2 ;;
    *.ttf) echo font/ttf ;;
    *.txt) echo "text/plain; charset=utf-8" ;;
    *.webmanifest) echo application/manifest+json ;;
    *.xpi) echo application/x-xpinstall ;;
    *) echo application/octet-stream ;;
  esac
}
TMP=$(mktemp)
PREV=$(mktemp)
for f in $(node -e 'console.log(require("./front-end/dist/assets.json").join("\n"))'); do
  if aws s3api head-object --bucket "$BUCKET" --key "$f" --region "$REGION" > /dev/null 2>&1; then continue; fi
  case "$f" in
    *.bin|*.wasm) brotli -q 11 -c "$DIST/$f" > "$TMP"
           aws s3 cp "$TMP" "s3://$BUCKET/$f" --region "$REGION" --content-type "$(type_of "$f")" \
             --content-encoding br --cache-control "$KEEP" --only-show-errors ;;
    *) aws s3 cp "$DIST/$f" "s3://$BUCKET/$f" --region "$REGION" --content-type "$(type_of "$f")" --cache-control "$KEEP" --only-show-errors ;;
  esac
  echo "Uploaded $f"
done
for f in $(cd "$DIST" && find . -type f ! -path './assets/*' ! -name assets.json ! -name '*.html' | sed 's#^\./##' | sort) \
         $(cd "$DIST" && find . -type f -name '*.html' | sed 's#^\./##' | sort); do
  aws s3 cp "$DIST/$f" "s3://$BUCKET/$f" --region "$REGION" --content-type "$(type_of "$f")" --cache-control "$CHECK" --only-show-errors
done
# Site files that neither this deploy nor the one before uses go, so a page opened before keeps working: everything
# but the published data (packages, models, the router, the function's zips). The first deploy that finds no
# assets.json removes nothing, since it can't tell what the one before used.
if aws s3 cp "s3://$BUCKET/assets.json" "$PREV" --region "$REGION" --only-show-errors 2> /dev/null; then
  aws s3api list-objects-v2 --bucket "$BUCKET" --region "$REGION" --query 'Contents[].Key' --output json |
    node -e '
      const { readFileSync } = require("fs");
      const keys = JSON.parse(readFileSync(0, "utf8")) ?? [];
      const dist = (d) => require("fs").readdirSync(d, { recursive: true, withFileTypes: true }).filter((e) => e.isFile())
        .map((e) => require("path").relative("front-end/dist", require("path").join(e.parentPath, e.name)));
      const keep = new Set([...dist("front-end/dist"), ...JSON.parse(readFileSync(process.argv[1], "utf8"))]);
      for (const k of keys) if (!keep.has(k) && !/^(packs|models|router|lambda)\//.test(k) && k !== "packages.json") console.log(k);' "$PREV" |
    while read -r f; do
      aws s3 rm "s3://$BUCKET/$f" --region "$REGION" --only-show-errors
      echo "Removed $f"
    done
fi
aws s3 cp "$DIST/assets.json" "s3://$BUCKET/assets.json" --region "$REGION" --content-type application/json --cache-control "$CHECK" --only-show-errors
rm -f "$TMP" "$PREV"

# Every page's address is cleared, found from the build (each folder with an index.html, as /folder/*), so a page
# added later is too: the code page (/code/, 2026-11-02) wasn't on a list written by hand, and CloudFront went on
# serving a day-old copy of it whose scripts a later deploy had removed, so the panel showed "Not found".
PAGES=$(cd "$DIST" && find . -mindepth 2 -name index.html | sed 's#^\./##; s#/index\.html$##; s#.*#/&/*#' | sort -u)
# And every file at the top, found from the build too: a list written by hand left out assets.json and sw.js, and
# CloudFront served the day-old assets.json after a release (2026-11-08), so the service worker kept the old files.
TOP=$(cd "$DIST" && find . -maxdepth 1 -type f | sed 's#^\./#/#' | sort)
# shellcheck disable=SC2086
aws cloudfront create-invalidation --distribution-id "$(output DistributionId)" --paths "/" "/chat/*" "/fonts/*" $PAGES $TOP \
  --query Invalidation.Id --output text > /dev/null
echo "Pages at $URL"

#!/bin/sh
# Publishes the site's large files for the release workflow (.github/workflows/release.yml): runs pack-publish
# into runs/site (the router, each domain's package at 4 bits, packages.json; the chat model is there already,
# from chat-export), packs that folder into site.tar and attaches it to a new GitHub Release named
# site-<date>-<time>. Nothing goes live: the workflow deploys the newest bundle when it is run, or the one named.
#
#   sh deploy/bundle-site.sh ["what changed"]
#   PUBLISH=0 sh deploy/bundle-site.sh ...   # runs/site as it is, without running pack-publish again
#
# Needs `gh`, logged in. A bundle is about 230 MB, almost all of it the chat model.
set -eu
cd "$(dirname "$0")/.."

[ "${PUBLISH:-1}" = 0 ] || ./target/release/activation-profiler pack-publish --out runs/site
TAG=site-$(date -u +%Y%m%d-%H%M)
TMP=$(mktemp -d)
tar -cf "$TMP/site.tar" -C runs/site .
NOTES=${1:-"The site's model, packages and router, from pack-publish."}
gh release create "$TAG" "$TMP/site.tar" --title "$TAG" --notes "$NOTES
Base model: $(node -e 'console.log(require("./runs/site/models/base.json").model)')
Packages: $(cd runs/site/packs && ls | tr '\n' ' ')"
rm -rf "$TMP"
echo "Bundle $TAG attached; run the release workflow (Actions > Release > Run workflow) to deploy it."

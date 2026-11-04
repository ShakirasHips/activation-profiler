#!/bin/sh
# Publishes the site's large files for the back-end release (.github/workflows/release-backend.yml): runs pack-publish
# into runs/site (the router, each domain's package at 4 bits, packages.json; the chat model is there already,
# from chat-export), packs that folder into site.tar and attaches it to a new GitHub Release named
# site-<date>-<time>. Nothing goes live: the workflow deploys the newest bundle when it is run, or the one named.
#
#   sh deploy/bundle-site.sh ["what changed"]
#   PUBLISH=0 sh deploy/bundle-site.sh ...   # runs/site as it is, without running pack-publish again
#
# Needs `gh`, logged in. A bundle is the chat's models above all (3.6 GB with the 2B and 4B beside the 0.8B): the tar
# goes up in parts under GitHub's 2 GB limit per asset (site.tar.aa, .ab, ...), which the workflow joins.
set -eu
cd "$(dirname "$0")/.."

[ "${PUBLISH:-1}" = 0 ] || ./target/release/activation-profiler pack-publish --out runs/site
TAG=site-$(date -u +%Y%m%d-%H%M)
TMP=$(mktemp -d)
tar -cf "$TMP/site.tar" -C runs/site .
split -b 1900m -a 2 "$TMP/site.tar" "$TMP/site.tar."
rm "$TMP/site.tar"
NOTES=${1:-"The site's model, packages and router, from pack-publish."}
gh release create "$TAG" "$TMP"/site.tar.* --title "$TAG" --notes "$NOTES
Base model: $(node -e 'console.log(require("./runs/site/models/base.json").model)')
Packages: $(cd runs/site/packs && ls | tr '\n' ' ')"
rm -rf "$TMP"
echo "Bundle $TAG attached; run Actions > Release back-end > Run workflow to deploy it."

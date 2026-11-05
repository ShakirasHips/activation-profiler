#!/bin/sh
# Publishes the site's large files for the back-end release (.github/workflows/release-backend.yml): packs runs/site
# (the router, each domain's package at 4 bits, packages.json, from pack-publish; the chat's models from chat-export)
# into site.tar and attaches it to a new GitHub Release named
# site-<date>-<time>. Nothing goes live: the workflow deploys the newest bundle when it is run, or the one named.
#
#   sh deploy/bundle-site.sh ["what changed"]   # runs/site as it is (the packages are published into it by hand:
#                                              # pack-publish --packs runs/build/<packs> --allow-worse ..., CLAUDE.md)
#   PUBLISH=1 sh deploy/bundle-site.sh ...     # runs pack-publish from runs/packs first (SmolLM2's packages: not the
#                                              # live ones; on 2026-11-05 this emptied runs/site/packs by mistake)
#
# Needs `gh`, logged in. A bundle is the chat's models above all (3.6 GB with the 2B and 4B beside the 0.8B): the tar
# goes up in parts under GitHub's 2 GB limit per asset (site.tar.aa, .ab, ...), which the workflow joins.
set -eu
cd "$(dirname "$0")/.."

[ "${PUBLISH:-0}" = 1 ] && ./target/release/activation-profiler pack-publish --out runs/site
TAG=site-$(date -u +%Y%m%d-%H%M)
# Under runs/build, not /tmp: on this machine /tmp is memory (16 GB), which a 5 GB tar and its parts filled once.
mkdir -p runs/build/tmp
TMP=$(mktemp -d runs/build/tmp/bundle.XXXXXX)
tar -cf "$TMP/site.tar" -C runs/site .
split -b 1900m -a 2 "$TMP/site.tar" "$TMP/site.tar."
rm "$TMP/site.tar"
NOTES=${1:-"The site's model, packages and router, from pack-publish."}
gh release create "$TAG" "$TMP"/site.tar.* --title "$TAG" --notes "$NOTES
Base model: $(node -e 'console.log(require("./runs/site/models/base.json").model)')
Packages: $(cd runs/site/packs && ls | tr '\n' ' ')"
rm -rf "$TMP"
echo "Bundle $TAG attached; run Actions > Release back-end > Run workflow to deploy it."

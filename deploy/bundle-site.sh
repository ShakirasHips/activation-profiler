#!/bin/sh
# Publishes the site's large files for the back-end release (.github/workflows/release-backend.yml): packs runs/site
# (the router, each domain's package at 4 bits, packages.json, from pack-publish; the chat's models from chat-export)
# into site.tar and attaches it to a new GitHub Release named
# site-<date>-<time>. Nothing goes live: the workflow deploys the newest bundle when it is run, or the one named.
#
#   sh deploy/bundle-site.sh ["what changed"]   # runs/site as it is, the files the live site lacks (FULL=1: all of
#                                              # it; the packages are published into it by hand:
#                                              # pack-publish --packs runs/build/<packs> --allow-worse ..., CLAUDE.md)
#   PUBLISH=1 sh deploy/bundle-site.sh ...     # runs pack-publish from runs/packs first (SmolLM2's packages: not the
#                                              # live ones; on 2026-11-05 this emptied runs/site/packs by mistake)
#
#   DRY=1 sh deploy/bundle-site.sh             # only list the files that would go
#
# Needs `gh`, logged in. A full bundle is the chat's models above all (4.8 GB with the 2B and 4B beside the 0.8B): the
# tar goes up in parts under GitHub's 2 GB limit per asset (site.tar.aa, .ab, ...), which the workflow joins.
set -eu
cd "$(dirname "$0")/.."

[ "${PUBLISH:-0}" = 1 ] && ./target/release/activation-profiler pack-publish --out runs/site
TAG=site-$(date -u +%Y%m%d-%H%M)
# Under runs/build, not /tmp: on this machine /tmp is memory (16 GB), which a 5 GB tar and its parts filled once.
mkdir -p runs/build/tmp
TMP=$(cd "$(mktemp -d runs/build/tmp/bundle.XXXXXX)" && pwd)
# Only what the live site doesn't serve already (FULL=1: all of runs/site). Every file under models/ and packs/ is
# named by its contents (chat-export, fetch_voice.py, pack-publish) and nothing deletes them from the bucket, so one
# the site answers for is this same file, and deploy-backend.sh uploads only files the bucket lacks anyway: until
# 2026-11-09 every bundle carried the whole 5 GB, chat models and all, to change a 0.8 MB package (33-60 minutes to
# upload). The router (which the router function is built from), packages.json, base.json and voice.json always go:
# they are small and not named by their contents. A model goes too when its gzip copy isn't live, which the deploy
# makes from it.
LIVE=${LIVE:-https://tiny-ai.duckii.dev}
(cd runs/site && find . -type f | sed 's#^\./##' | sort) > "$TMP/all"
if [ "${FULL:-0}" = 1 ]; then
  cp "$TMP/all" "$TMP/files"
else
  grep -E '^(router/|packages\.json$|models/base\.json$|models/voice\.json$)' "$TMP/all" > "$TMP/files" || true
  grep -vE '^(router/|packages\.json$|models/base\.json$|models/voice\.json$)' "$TMP/all" |
    xargs -P 16 -I{} sh -c 'curl -sfI -o /dev/null "$0/{}" || echo "{}"' "$LIVE" >> "$TMP/files"
  node -e 'const b = require("./runs/site/models/base.json"); for (const m of [b, ...(b.others ?? [])]) console.log(m.path)' |
    xargs -P 4 -I{} sh -c 'curl -sfI -o /dev/null "$0/{}.gz" || echo "{}"' "$LIVE" >> "$TMP/files"
  sort -u -o "$TMP/files" "$TMP/files"
fi
echo "Bundling $(wc -l < "$TMP/files") of $(wc -l < "$TMP/all") files ($(cd runs/site && du -cb $(cat "$TMP/files") | tail -1 | cut -f1 | numfmt --to=si)B):"
sed 's/^/  /' "$TMP/files"
# DRY=1: only say what would go.
if [ "${DRY:-0}" = 1 ]; then rm -rf "$TMP"; exit 0; fi
tar -cf "$TMP/site.tar" -C runs/site -T "$TMP/files"
split -b 1900m -a 2 "$TMP/site.tar" "$TMP/site.tar."
rm "$TMP/site.tar"
NOTES=${1:-"The site's model, packages and router, from pack-publish."}
gh release create "$TAG" "$TMP"/site.tar.* --title "$TAG" --notes "$NOTES
Base model: $(node -e 'console.log(require("./runs/site/models/base.json").model)')
Packages: $(cd runs/site/packs && ls | tr '\n' ' ')"
rm -rf "$TMP"
echo "Bundle $TAG attached; run Actions > Release back-end > Run workflow to deploy it."

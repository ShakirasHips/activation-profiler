#!/bin/sh
# Puts the whole site online, or takes it down: the back end (deploy-backend.sh: the stack, the router and the
# published data), then the pages (deploy-frontend.sh). Releases deploy each on its own through GitHub
# (.github/workflows/release-backend.yml and release-frontend.yml); run this from here only to set the site up or
# take it down. Settings in deploy/site-env.sh.
#
#   sh deploy/deploy-packs.sh               # both, back end first
#   sh deploy/deploy-packs.sh --delete      # remove the stack and the files
set -eu
cd "$(dirname "$0")/.."
. deploy/site-env.sh

if [ "${1:-}" = "--delete" ]; then
  aws s3 rm "s3://$(output BucketName)" --recursive --region "$REGION"
  aws cloudformation delete-stack --region "$REGION" --stack-name "$STACK"
  echo "Deleting $STACK (CloudFront takes a while)..."
  aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name "$STACK"
  rm -f runs/server.txt
  echo "Deleted $STACK."
  exit 0
fi

sh deploy/deploy-backend.sh
sh deploy/deploy-frontend.sh

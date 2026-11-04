#!/bin/sh
# The site's back end (deploy/packs.yaml): the stack itself (an S3 bucket, the router as a Lambda function and the
# CloudFront distribution, at DOMAIN with its certificate from cert.yaml's stack in us-east-1), and the published
# data in the bucket: the packages, the chat's model, the router's files and packages.json. Publishes the packages
# first (pack-publish -> runs/site; the model is there already, from chat-export) unless PUBLISH=0, uploads the
# package folders and models once each (named by their contents, so cached for a year), then the router: its
# files, the function's zip (Rust, back-end/router-lambda, with the router inside) and a stack update that switches
# the function to it, so it never names a package not uploaded yet. router.json goes last. Writes the address to
# runs/server.txt, where the GUI's Ask section finds it. The pages are deploy-frontend.sh's.
#
#   sh deploy/deploy-backend.sh             # settings in deploy/site-env.sh
#
# Releases go through GitHub (.github/workflows/release-backend.yml), which runs this with SITE set to a bundle
# from deploy/bundle-site.sh and PUBLISH=0. Needs the AWS CLI, signed in. The first run makes the stack: 5-10
# minutes (the distribution).
set -eu
cd "$(dirname "$0")/.."
. deploy/site-env.sh

[ "${PUBLISH:-1}" = 0 ] || ./target/release/activation-profiler pack-publish --out "$SITE"

# The address: its certificate (us-east-1, where CloudFront needs it) and the hosted zone its records go in.
WITH_DOMAIN=""
if [ -n "$DOMAIN" ]; then
  PARENT=${DOMAIN#*.}
  ZONE=$(aws route53 list-hosted-zones-by-name --dns-name "$PARENT" --query "HostedZones[?Name=='$PARENT.' && Config.PrivateZone==\`false\`].Id | [0]" --output text)
  if [ "$ZONE" = "None" ] || [ -z "$ZONE" ]; then
    echo "No public Route 53 hosted zone for $PARENT in this account." >&2
    exit 1
  fi
  ZONE=${ZONE#/hostedzone/}
  CERT_STACK=$(echo "$DOMAIN" | tr . -)-cert
  aws cloudformation describe-stacks --region us-east-1 --stack-name "$CERT_STACK" > /dev/null 2>&1 ||
    aws cloudformation deploy --region us-east-1 --stack-name "$CERT_STACK" --template-file deploy/cert.yaml \
      --parameter-overrides "DomainName=$DOMAIN" "HostedZoneId=$ZONE" --no-fail-on-empty-changeset
  CERT=$(aws cloudformation describe-stacks --region us-east-1 --stack-name "$CERT_STACK" --query "Stacks[0].Outputs[?OutputKey=='CertificateArn'].OutputValue" --output text)
  # CloudFront gives an address to one distribution only.
  HOLDER=$(aws cloudfront list-distributions --query "DistributionList.Items[?Aliases.Items && contains(Aliases.Items, '$DOMAIN')].Id | [0]" --output text)
  if [ "$HOLDER" != "None" ] && ! aws cloudformation describe-stack-resources --region "$REGION" --stack-name "$STACK" \
       --query "StackResources[?PhysicalResourceId=='$HOLDER']" --output text 2> /dev/null | grep -q .; then
    echo "$DOMAIN belongs to another CloudFront distribution ($HOLDER); remove it from that one first." >&2
    exit 1
  fi
  WITH_DOMAIN="DomainName=$DOMAIN HostedZoneId=$ZONE CertificateArn=$CERT"
fi

# Cap the router at MAX_CONCURRENCY copies (default 10) where the account's limit leaves room to reserve them.
# AWS keeps at least 100 unreserved (all of it, on new accounts limited to 10 or 50), so a small account is capped
# by its limit already.
LIMIT=$(aws lambda get-account-settings --region "$REGION" --query AccountLimit.ConcurrentExecutions --output text)
CAP=${MAX_CONCURRENCY:-10}
if [ "$LIMIT" -lt $((CAP + 100)) ]; then CAP=0; fi
echo "Stack: $STACK in $REGION (account Lambda limit $LIMIT, reserving $CAP for the router, 0 is none)..."
# The first time, the stack with a placeholder function: the bucket must exist before the function's zip can go in
# it. Later deploys change the stack once, below, with the new zip.
if ! aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" > /dev/null 2>&1; then
  aws cloudformation deploy --region "$REGION" --stack-name "$STACK" --template-file deploy/packs.yaml \
    --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset --parameter-overrides "MaxConcurrency=$CAP" "CodeKey=" $WITH_DOMAIN
fi
BUCKET=$(output BucketName)
URL=$(output Url)

NOTES_TMP=$(mktemp)
for f in $(cd "$SITE" && find packs models -type f ! -name base.json ! -name voice.json | sort); do
  if aws s3api head-object --bucket "$BUCKET" --key "$f" --region "$REGION" > /dev/null 2>&1; then continue; fi
  case "$f" in
    # A package's notes are plain text, 15-20 MB with Wikipedia's articles: stored brotli-compressed (about a fifth),
    # which browsers undo themselves. CloudFront compresses neither octet-streams nor anything over 10 MB.
    */notes.jsonl) brotli -q 11 -c "$SITE/$f" > "$NOTES_TMP"
      aws s3 cp "$NOTES_TMP" "s3://$BUCKET/$f" --region "$REGION" --content-type application/x-ndjson \
        --content-encoding br --cache-control "$KEEP" --only-show-errors ;;
    *) aws s3 cp "$SITE/$f" "s3://$BUCKET/$f" --region "$REGION" --content-type application/octet-stream --cache-control "$KEEP" --only-show-errors ;;
  esac
  echo "Uploaded $f"
done
rm -f "$NOTES_TMP"
# The chat's model also as a gzip copy, <model>.bin.gz (340.7 MB for Qwen3.5's 379.2), which the page downloads and
# undoes as it comes (front-end/chat/unzip.js); the file itself stays for browsers that can't. Plain bytes, not
# Content-Encoding, so a dropped download carries on from the byte it got to (resume.js). Named by the model's
# contents as the file is, so made and uploaded once; the base.json uploaded below names it ("gzip": path, bytes).
MODEL=$(node -e 'console.log(JSON.parse(require("fs").readFileSync(process.argv[1])).path)' "$SITE/models/base.json")
GZ="$MODEL.gz"
if ! GZ_BYTES=$(aws s3api head-object --bucket "$BUCKET" --key "$GZ" --region "$REGION" --query ContentLength --output text 2> /dev/null); then
  GZ_TMP=$(mktemp)
  gzip -9 -n -c "$SITE/$MODEL" > "$GZ_TMP"
  aws s3 cp "$GZ_TMP" "s3://$BUCKET/$GZ" --region "$REGION" --content-type application/octet-stream --cache-control "$KEEP" --only-show-errors
  GZ_BYTES=$(wc -c < "$GZ_TMP")
  rm -f "$GZ_TMP"
  echo "Uploaded $GZ"
fi
BASE_TMP=$(mktemp)
node -e 'const fs = require("fs"), [, file, path, bytes, out] = process.argv; const b = JSON.parse(fs.readFileSync(file));
  fs.writeFileSync(out, JSON.stringify({ ...b, gzip: { path, bytes: Number(bytes) } }, null, 2) + "\n");' \
  "$SITE/models/base.json" "$GZ" "$GZ_BYTES" "$BASE_TMP"
# The site's other models (base.json's `others`, chosen in the chat's settings): each its gzip copy too, named in its entry.
for OTHER in $(node -e 'for (const o of JSON.parse(require("fs").readFileSync(process.argv[1])).others ?? []) console.log(o.path)' "$BASE_TMP"); do
  OGZ="$OTHER.gz"
  if ! OGZ_BYTES=$(aws s3api head-object --bucket "$BUCKET" --key "$OGZ" --region "$REGION" --query ContentLength --output text 2> /dev/null); then
    GZ_TMP=$(mktemp)
    gzip -9 -n -c "$SITE/$OTHER" > "$GZ_TMP"
    aws s3 cp "$GZ_TMP" "s3://$BUCKET/$OGZ" --region "$REGION" --content-type application/octet-stream --cache-control "$KEEP" --only-show-errors
    OGZ_BYTES=$(wc -c < "$GZ_TMP")
    rm -f "$GZ_TMP"
    echo "Uploaded $OGZ"
  fi
  node -e 'const fs = require("fs"), [, file, model, path, bytes] = process.argv; const b = JSON.parse(fs.readFileSync(file));
    b.others = b.others.map((o) => (o.path === model ? { ...o, gzip: { path, bytes: Number(bytes) } } : o));
    fs.writeFileSync(file, JSON.stringify(b, null, 2) + "\n");' "$BASE_TMP" "$OTHER" "$OGZ" "$OGZ_BYTES"
done
# Clients read router.json and the embedder (named by its contents, so cached for good) through CloudFront; the
# function has its own copy of router.json and the centroids. router.json last, since it names the others.
for f in $(cd "$SITE/router" && ls | grep -v '^router.json$'); do
  case "$f" in embedder-*) cache="$KEEP" ;; *) cache="public, no-cache" ;; esac
  aws s3 cp "$SITE/router/$f" "s3://$BUCKET/router/$f" --region "$REGION" --content-type application/octet-stream --cache-control "$cache" --only-show-errors
done

# The function: the router's binary with this router.json and centroids inside, under a name from its contents,
# and the stack pointed at it.
sh back-end/router-lambda/build.sh "$SITE"
KEY="lambda/router-$(sha256sum back-end/router-lambda/function.zip | cut -c1-16).zip"
aws s3 cp back-end/router-lambda/function.zip "s3://$BUCKET/$KEY" --region "$REGION" --only-show-errors
aws cloudformation deploy --region "$REGION" --stack-name "$STACK" --template-file deploy/packs.yaml \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset --parameter-overrides "MaxConcurrency=$CAP" "CodeKey=$KEY" $WITH_DOMAIN || {
  # Say why: the newest failed events of the stack's resources.
  aws cloudformation describe-stack-events --region "$REGION" --stack-name "$STACK" --max-items 30 \
    --query "StackEvents[?contains(ResourceStatus, 'FAILED')].[Timestamp, LogicalResourceId, ResourceStatusReason]" --output text >&2
  exit 1
}
echo "Router function updated ($KEY)"

aws s3 cp "$SITE/router/router.json" "s3://$BUCKET/router/router.json" --region "$REGION" --content-type application/json --cache-control "public, no-cache" --only-show-errors
echo "Uploaded the router"

# Which model the chat loads (with its gzip copy, above), and the packages page's list: checked on every load.
aws s3 cp "$BASE_TMP" "s3://$BUCKET/models/base.json" --region "$REGION" --content-type application/json --cache-control "$CHECK" --only-show-errors
rm -f "$BASE_TMP"
# Which voice models voice mode loads (scripts/fetch_voice.py), if there are any.
if [ -f "$SITE/models/voice.json" ]; then
  aws s3 cp "$SITE/models/voice.json" "s3://$BUCKET/models/voice.json" --region "$REGION" --content-type application/json --cache-control "$CHECK" --only-show-errors
fi
aws s3 cp "$SITE/packages.json" "s3://$BUCKET/packages.json" --region "$REGION" --content-type application/json --cache-control "$CHECK" --only-show-errors

# CloudFront keeps the files under their own names a day: the ones this deploy changed go.
aws cloudfront create-invalidation --distribution-id "$(output DistributionId)" \
  --paths "/packages.json" "/models/base.json" "/models/voice.json" "/router/router.json" --query Invalidation.Id --output text > /dev/null
if [ -d runs ]; then echo "$URL" > runs/server.txt; fi
echo "Back end at $URL (bucket $BUCKET in $REGION)"

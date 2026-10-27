#!/bin/sh
# Puts the whole site online at DOMAIN (deploy/packs.yaml): the router as a Lambda function (Rust,
# back-end/router-lambda), and the packages, the browser chat's model and its page (front-end/chat/chat.html, at the
# root), the packages page (/packages/) and the next-word guesser (/guesser/, built by front-end/guesser/build.mjs)
# in S3, all behind one CloudFront distribution. The certificate is cert.yaml's stack in us-east-1. Publishes the packages first (pack-publish -> runs/site; the model is there already,
# from chat-export), uploads the files (package folders and models once each: they are named by their contents, so
# cached for a year), then the router: its files, the function's zip (with the router inside) and a stack update
# that switches the function to it, so it never names a package not uploaded yet. router.json goes last, then the
# page. The page embeds each conversation itself and sends only the vectors to /route. Writes the address to
# runs/server.txt, where the GUI's Ask section finds it.
#
#   sh deploy/deploy-packs.sh               # SITE_REGION (default ap-southeast-2), STACK (default packs-router),
#                                           # DOMAIN (default tiny-ai.duckii.dev; DOMAIN= for CloudFront's address)
#   sh deploy/deploy-packs.sh --delete      # remove the stack and the files
#
# Releases go through GitHub (.github/workflows/release.yml), which runs this with SITE set to a bundle from
# deploy/bundle-site.sh and PUBLISH=0 (the bundle is pack-publish's output already). Run it from here only to set
# the site up or take it down. Needs the AWS CLI, signed in. The first run takes 5-10 minutes (the distribution).
set -eu
cd "$(dirname "$0")/.."

REGION=${SITE_REGION:-ap-southeast-2}
STACK=${STACK:-packs-router}
DOMAIN=${DOMAIN-tiny-ai.duckii.dev}
SITE=${SITE:-runs/site}
export AWS_PAGER=""

output() { # key
  aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}

if [ "${1:-}" = "--delete" ]; then
  aws s3 rm "s3://$(output BucketName)" --recursive --region "$REGION"
  aws cloudformation delete-stack --region "$REGION" --stack-name "$STACK"
  echo "Deleting $STACK (CloudFront takes a while)..."
  aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name "$STACK"
  rm -f runs/server.txt
  echo "Deleted $STACK."
  exit 0
fi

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

KEEP="public, max-age=31536000, immutable"
for f in $(cd "$SITE" && find packs models -type f ! -name base.json | sort); do
  if aws s3api head-object --bucket "$BUCKET" --key "$f" --region "$REGION" > /dev/null 2>&1; then continue; fi
  aws s3 cp "$SITE/$f" "s3://$BUCKET/$f" --region "$REGION" --content-type application/octet-stream --cache-control "$KEEP" --only-show-errors
  echo "Uploaded $f"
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

# The page, checked on every load; base.json (which model it loads) too.
aws s3 cp "$SITE/models/base.json" "s3://$BUCKET/models/base.json" --region "$REGION" --content-type application/json --cache-control "public, no-cache" --only-show-errors
aws s3 cp "$SITE/packages.json" "s3://$BUCKET/packages.json" --region "$REGION" --content-type application/json --cache-control "public, no-cache" --only-show-errors
# Under the same folders as front-end/, so the page's imports (../guesser/, ../embedder/) resolve as they do here.
# site.css, site.js, the font, the favicon and the link preview (og.png) are every page's; 404.html is what
# CloudFront answers for any address that has nothing.
# The shared files go first, so no page is ever served before the stylesheet and font it names.
for f in site.css site.js fonts/geist-mono-400.woff2 fonts/geist-mono-600.woff2 fonts/OFL.txt favicon.svg og.png 404.html \
         chat/chat.html chat/chat-app.js chat/duck.js chat/md.js chat/chat-worker.js chat/chat-model.js chat/chat-gpu.js chat/chat-route.js chat/followups.js \
         packages/index.html packages/packages.js guesser/guesser.js guesser/head-duck.js guesser/guesser-gpu.js guesser/guesser-wasm.js embedder/embedder.js \
         about/index.html; do
  case "$f" in
    *.html) type="text/html; charset=utf-8" ;;
    *.css) type="text/css; charset=utf-8" ;;
    *.svg) type="image/svg+xml" ;;
    *.png) type="image/png" ;;
    *.woff2) type="font/woff2" ;;
    *.txt) type="text/plain; charset=utf-8" ;;
    *) type="text/javascript; charset=utf-8" ;;
  esac
  aws s3 cp "front-end/$f" "s3://$BUCKET/$f" --region "$REGION" --content-type "$type" --cache-control "public, no-cache" --only-show-errors
done

# The guesser under guesser/, built with every file but index.html named by its contents, so those are kept for a
# year and only new ones go up; binary files brotli-compressed (CloudFront doesn't compress binary types). The
# chat's imports of guesser.js and its kernels, uploaded above under their own names, sit beside them.
node front-end/guesser/build.mjs front-end/guesser/dist > /dev/null
TMP=$(mktemp)
PREV=$(mktemp)
for f in $(node -e 'console.log(require("./front-end/guesser/dist/manifest.json").files.join("\n"))'); do
  [ "$f" = index.html ] && continue
  if aws s3api head-object --bucket "$BUCKET" --key "guesser/$f" --region "$REGION" > /dev/null 2>&1; then continue; fi
  case "$f" in
    *.js) aws s3 cp "front-end/guesser/dist/$f" "s3://$BUCKET/guesser/$f" --region "$REGION" --content-type "text/javascript; charset=utf-8" \
            --cache-control "$KEEP" --only-show-errors ;;
    *.json) aws s3 cp "front-end/guesser/dist/$f" "s3://$BUCKET/guesser/$f" --region "$REGION" --content-type application/json \
            --cache-control "$KEEP" --only-show-errors ;;
    *) brotli -q 11 -c "front-end/guesser/dist/$f" > "$TMP"
       aws s3 cp "$TMP" "s3://$BUCKET/guesser/$f" --region "$REGION" --content-type application/octet-stream \
         --content-encoding br --cache-control "$KEEP" --only-show-errors ;;
  esac
  echo "Uploaded guesser/$f"
done
aws s3 cp "s3://$BUCKET/guesser/manifest.json" "$PREV" --region "$REGION" --only-show-errors 2> /dev/null || echo '{"files":[]}' > "$PREV"
aws s3 cp front-end/guesser/dist/index.html "s3://$BUCKET/guesser/index.html" --region "$REGION" --content-type "text/html; charset=utf-8" \
  --cache-control "public, no-cache" --only-show-errors
aws s3 cp front-end/guesser/dist/manifest.json "s3://$BUCKET/guesser/manifest.json" --region "$REGION" --content-type application/json \
  --cache-control "public, no-cache" --only-show-errors
# Guesser files that neither this deploy nor the one before uses go, so a page opened before keeps working.
aws s3api list-objects-v2 --bucket "$BUCKET" --region "$REGION" --prefix guesser/ --query 'Contents[].Key' --output json |
  node -e '
    const keys = JSON.parse(require("fs").readFileSync(0, "utf8")) ?? [];
    const keep = new Set(["manifest.json", "guesser.js", "guesser-gpu.js", "guesser-wasm.js", "head-duck.js",
      ...require("./front-end/guesser/dist/manifest.json").files, ...JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")).files]);
    for (const k of keys) if (!keep.has(k.slice("guesser/".length))) console.log(k);' "$PREV" |
  while read -r f; do
    aws s3 rm "s3://$BUCKET/$f" --region "$REGION" --only-show-errors
    echo "Removed $f"
  done
rm -f "$TMP" "$PREV"
echo "Uploaded the guesser"

aws cloudfront create-invalidation --distribution-id "$(output DistributionId)" --paths "/" "/chat/*" "/packages/*" "/packages.json" "/guesser/*" "/embedder/*" "/models/base.json" "/router/router.json" \
  "/about/*" "/fonts/*" "/site.css" "/site.js" "/favicon.svg" "/og.png" "/404.html" --query Invalidation.Id --output text > /dev/null
echo "Uploaded the pages"

if [ -d runs ]; then echo "$URL" > runs/server.txt; fi
echo "Site at $URL (bucket $BUCKET in $REGION); try:"
echo "  ./target/release/activation-profiler ask --gpu --server $URL \"Hey, how are you?\""

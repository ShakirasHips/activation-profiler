#!/bin/sh
# Puts the next-word guesser page (web/) online at a subdomain, in two CloudFormation stacks: the certificate
# (cert.yaml) in us-east-1, where CloudFront needs it, and the site (site.yaml: S3 bucket, CloudFront, DNS) in
# SITE_REGION, where the bucket lives. Then uploads the page and clears CloudFront's cache.
#
#   sh deploy/deploy.sh [domain]            # default: tiny-ai.duckii.dev
#   SITE_REGION=us-east-1 sh deploy/deploy.sh   # the bucket elsewhere (default: ap-southeast-2, Sydney)
#   sh deploy/deploy.sh --delete [domain]   # remove both stacks and the files
#
# Needs the AWS CLI, signed in to the account whose Route 53 holds the parent domain's hosted zone. The first run
# takes 5-15 minutes (the certificate and the distribution).
set -eu
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--delete" ]; then
  DELETE=1
  shift
fi
DOMAIN=${1:-tiny-ai.duckii.dev}
PARENT=${DOMAIN#*.}
NAME=$(echo "$DOMAIN" | tr . -)
CERT_STACK=$NAME-cert
SITE_STACK=$NAME-site
CERT_REGION=us-east-1
SITE_REGION=${SITE_REGION:-ap-southeast-2}
export AWS_PAGER=""

output() { # region, stack, key
  aws cloudformation describe-stacks --region "$1" --stack-name "$2" --query "Stacks[0].Outputs[?OutputKey=='$3'].OutputValue" --output text
}

if [ -n "${DELETE:-}" ]; then
  # The bucket must be empty, and the distribution gone, before the certificate it uses can go.
  aws s3 rm "s3://$(output "$SITE_REGION" "$SITE_STACK" BucketName)" --recursive --region "$SITE_REGION"
  aws cloudformation delete-stack --region "$SITE_REGION" --stack-name "$SITE_STACK"
  echo "Deleting $SITE_STACK (CloudFront takes a while)..."
  aws cloudformation wait stack-delete-complete --region "$SITE_REGION" --stack-name "$SITE_STACK"
  aws cloudformation delete-stack --region "$CERT_REGION" --stack-name "$CERT_STACK"
  aws cloudformation wait stack-delete-complete --region "$CERT_REGION" --stack-name "$CERT_STACK"
  echo "Deleted $SITE_STACK and $CERT_STACK."
  exit 0
fi

ZONE=$(aws route53 list-hosted-zones-by-name --dns-name "$PARENT" --query "HostedZones[?Name=='$PARENT.' && Config.PrivateZone==\`false\`].Id | [0]" --output text)
if [ "$ZONE" = "None" ] || [ -z "$ZONE" ]; then
  echo "No public Route 53 hosted zone for $PARENT in this account." >&2
  exit 1
fi
ZONE=${ZONE#/hostedzone/}

echo "Certificate: $CERT_STACK in $CERT_REGION..."
aws cloudformation deploy --region "$CERT_REGION" --stack-name "$CERT_STACK" --template-file deploy/cert.yaml \
  --parameter-overrides "DomainName=$DOMAIN" "HostedZoneId=$ZONE" --no-fail-on-empty-changeset
CERT=$(output "$CERT_REGION" "$CERT_STACK" CertificateArn)

echo "Site: $SITE_STACK in $SITE_REGION..."
aws cloudformation deploy --region "$SITE_REGION" --stack-name "$SITE_STACK" --template-file deploy/site.yaml \
  --parameter-overrides "DomainName=$DOMAIN" "HostedZoneId=$ZONE" "CertificateArn=$CERT" --no-fail-on-empty-changeset

BUCKET=$(output "$SITE_REGION" "$SITE_STACK" BucketName)
DIST=$(output "$SITE_REGION" "$SITE_STACK" DistributionId)

# The page's files only (not the tests or sources), each with its type. The model is sent gzipped (CloudFront
# doesn't compress binary types itself); browsers unpack it.
# Browsers check for a newer copy on every load (a small request, answered "not modified" when nothing changed),
# so a deploy shows up straight away.
CACHE="public, no-cache"
put() { # file, content type
  aws s3 cp "web/$1" "s3://$BUCKET/$1" --region "$SITE_REGION" --content-type "$2" --cache-control "$CACHE" --only-show-errors
}
put index.html "text/html; charset=utf-8"
put worker.js "text/javascript; charset=utf-8"
put guesser.js "text/javascript; charset=utf-8"
put matvec-wasm.js "text/javascript; charset=utf-8"
TMP=$(mktemp)
gzip -9 -c web/guesser.bin > "$TMP"
aws s3 cp "$TMP" "s3://$BUCKET/guesser.bin" --region "$SITE_REGION" --content-type application/octet-stream \
  --content-encoding gzip --cache-control "$CACHE" --only-show-errors
rm -f "$TMP"

aws cloudfront create-invalidation --distribution-id "$DIST" --paths "/*" --query Invalidation.Id --output text > /dev/null
echo "Live at $(output "$SITE_REGION" "$SITE_STACK" Url) (bucket $BUCKET in $SITE_REGION, CloudFront $(output "$SITE_REGION" "$SITE_STACK" DistributionDomain))"

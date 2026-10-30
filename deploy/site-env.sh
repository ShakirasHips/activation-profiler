# What the site's deploy scripts share (sourced by deploy-backend.sh and deploy-frontend.sh): where the site is,
# its stack, and how its files are cached. SITE_REGION (default ap-southeast-2), STACK (default packs-router),
# DOMAIN (default tiny-ai.duckii.dev; DOMAIN= for CloudFront's own address), SITE (default runs/site).
REGION=${SITE_REGION:-ap-southeast-2}
STACK=${STACK:-packs-router}
DOMAIN=${DOMAIN-tiny-ai.duckii.dev}
SITE=${SITE:-runs/site}
export AWS_PAGER=""

output() { # key
  aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}

# Files named by their contents: kept for a year.
KEEP="public, max-age=31536000, immutable"
# Files under their own names: browsers check them on every load, and CloudFront keeps them a day and answers those
# checks itself; each deploy's invalidation clears what it changed. (no-cache made CloudFront keep them for its
# minimum of a second, so nearly every check went through to S3.)
CHECK="public, max-age=0, must-revalidate, s-maxage=86400"

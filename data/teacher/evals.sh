#!/bin/sh
# The held-out answers for the domains whose run.sh pass ran out of memory at batch 48 (their training answers stay),
# then overnight.sh.
cd "$(dirname "$0")/../.."
B=./target/release/activation-profiler
T=unsloth/Llama-3.1-8B-Instruct
for d in gardening diy fitness pets parenting; do
  [ -s data/teacher/$d/eval.jsonl ] && continue
  echo "== $d eval"
  $B pack-distill --gpu --model $T --eval data/domains/$d/eval.jsonl:400 \
    --system "$(cat data/domains/teacher-system.txt)" --batch 24 --max-tokens 400 --temperature 0.7 --out data/teacher/$d 2>&1 | tr '\r' '\n' | tail -1
done
sh data/teacher/overnight.sh

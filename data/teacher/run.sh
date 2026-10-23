#!/bin/sh
# Llama-3.1-8B-Instruct's answers to each domain's questions (pack-distill), then the small-talk openers (pass 1).
cd "$(dirname "$0")/../.."
B=./target/release/activation-profiler
T=unsloth/Llama-3.1-8B-Instruct
for d in law finance cooking travel gardening diy fitness pets cars parenting; do
  [ -s data/teacher/$d/eval.jsonl ] && continue
  echo "== $d"
  $B pack-distill --gpu --model $T --train data/domains/$d/train.jsonl:4000 --eval data/domains/$d/eval.jsonl:400 \
    --system "$(cat data/domains/teacher-system.txt)" --batch 48 --max-tokens 400 --temperature 0.7 --out data/teacher/$d 2>&1 | tr '\r' '\n' | tail -2
done
if [ ! -s data/teacher/smalltalk-users/eval.jsonl ]; then
  echo "== smalltalk users"
  $B pack-distill --gpu --model $T --train data/domains/smalltalk/instructions-train.jsonl:3300 \
    --eval data/domains/smalltalk/instructions-eval.jsonl:300 \
    --system "You write realistic messages that real people type to an AI chat assistant. Write exactly what the person would type, nothing else." \
    --batch 48 --max-tokens 96 --temperature 1.0 --out data/teacher/smalltalk-users 2>&1 | tr '\r' '\n' | tail -2
fi
echo done

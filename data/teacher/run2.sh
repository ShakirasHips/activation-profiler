#!/bin/sh
# After run.sh: the small-talk replies (pass 2: the teacher answers the messages pass 1 wrote). evals.sh then
# fills in the held-out answers that ran out of memory and runs overnight.sh (our own 135M base, packages, judge).
cd "$(dirname "$0")/../.."
B=./target/release/activation-profiler
while pgrep -f "sh data/teacher/run.sh" > /dev/null; do sleep 30; done
mkdir -p data/teacher/smalltalk-prompts
for p in train eval; do python3 -I data/teacher/convert_users.py data/teacher/smalltalk-users/$p.jsonl data/teacher/smalltalk-prompts/$p.jsonl; done
echo "== smalltalk replies"
$B pack-distill --gpu --model unsloth/Llama-3.1-8B-Instruct --train data/teacher/smalltalk-prompts/train.jsonl:3300 \
  --eval data/teacher/smalltalk-prompts/eval.jsonl:300 --batch 48 --max-tokens 96 --temperature 0.7 \
  --out data/teacher/smalltalk 2>&1 | tr '\r' '\n' | grep -v "prompts, " ; wc -l data/teacher/smalltalk/*.jsonl
echo done

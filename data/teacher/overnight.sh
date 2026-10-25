#!/bin/sh
# After run.sh and run2.sh (the teacher's answers): our own 135M base and packages on it, alongside packages on the
# 360M trained on the teacher's answers, then every candidate's answers to held-out questions, rated by the 8B.
# base-train at batch 2 needs about 10 GB, so it fits next to a 360M package (8 GB); the 135M's packages follow it.
cd "$(dirname "$0")/../.."
B=./target/release/activation-profiler
T=unsloth/Llama-3.1-8B-Instruct
DOMAINS="law finance cooking travel gardening diy fitness pets cars parenting"
while pgrep -f "^sh data/teacher/run2?\.sh" > /dev/null; do sleep 60; done
DATA=$(for d in $DOMAINS smalltalk; do printf 'data/teacher/%s,' $d; done)data/domains/general
TEST=$DATA

packs() { # name model
  for d in $DOMAINS; do
    [ -f runs/packs-$1/$d-r2/pack.json ] && continue
    $B pack-train --gpu --model $2 --data data/teacher/$d --rank 2 --steps 5000 --batch 1 --seq-len 512 \
      --out runs/packs-$1/$d-r2 > runs/logs/pack-$1-$d.log 2>&1 || { echo "pack-train $1 $d failed:"; tail -2 runs/logs/pack-$1-$d.log; }
    grep "Test half" runs/logs/pack-$1-$d.log | sed "s|^|$1 $d: |"
  done
}

mkdir -p runs/logs
echo "== own 135M base then its packages, alongside the 360M's packages $(date)"
(
  # Batch 8 doesn't fit in 24 GB (the f32 logits over 49k tokens), so batch 2 for four times the steps: the same
  # tokens. The memory pool is trimmed every step: at batch 4 it grew until the run ran out of memory at step 7,150.
  [ -f runs/models/own-135m/base-train.json ] || TINY_POOL_TRIM=1 $B base-train --gpu --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --data "$DATA" --steps 24000 --batch 2 --eval-every 2000 --seq-len 512 --out runs/models/own-135m > runs/logs/base-train.log 2>&1 \
    || { echo "base-train failed:"; tail -2 runs/logs/base-train.log; }
  grep -v "^step " runs/logs/base-train.log
  [ -f runs/models/own-135m/model.safetensors ] && packs own-135m runs/models/own-135m
) &
packs t360 HuggingFaceTB/SmolLM2-360M-Instruct
wait

echo "== answers $(date)"
mkdir -p runs/answers
answer() { # name model [packs]
  [ -s runs/answers/$1.jsonl ] && return
  $B pack-answer --gpu --model $2 ${3:+--packs $3} --data "$TEST" --held-out 100000 --per-domain 40 --out runs/answers/$1.jsonl 2>&1 | tail -1
}
answer 360m HuggingFaceTB/SmolLM2-360M-Instruct
answer 360m-oldpacks HuggingFaceTB/SmolLM2-360M-Instruct runs/packs-reddit
answer 360m-newpacks HuggingFaceTB/SmolLM2-360M-Instruct runs/packs
answer 135m HuggingFaceTB/SmolLM2-135M-Instruct
answer own135m runs/models/own-135m
answer own135m-packs runs/models/own-135m runs/packs-own-135m

echo "== judge $(date)"
$B judge --gpu --model $T runs/answers/360m.jsonl runs/answers/360m-oldpacks.jsonl runs/answers/360m-newpacks.jsonl runs/answers/135m.jsonl \
  runs/answers/own135m.jsonl runs/answers/own135m-packs.jsonl 2>&1 | grep -v "^judged"
echo "done $(date)"

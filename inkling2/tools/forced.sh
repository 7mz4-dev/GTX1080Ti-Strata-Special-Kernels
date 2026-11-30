#!/bin/bash
# forced.sh OUT_PREFIX [env ...]: teacher-forced run of the engine (prompt + forced continuation, top-40 per step),
# for topk_compare.py.  Uses tools/kl-prompt.ids and tools/kl-follow.ids (and -2 variants), --window 1, no lookup.
OUT=$1; shift
M=${MODEL:-/home/test/models-sata/inkling2/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf}
EXE=${EXE:-/home/test/Inkling2-P100/src/build-sm60/strata-poly}
T=/home/test/Inkling2-P100/tools
for k in 1 2; do
  P=$(cat $T/kl-prompt-$k.ids); F=$(cat $T/kl-follow-$k.ids); N=$(echo "$F" | tr ',' '\n' | wc -l)
  env "$@" CUDA_VISIBLE_DEVICES=0 $EXE --model $M --tokens $P --follow $F --max-new $N --max-context 32768 --kv ${KV:-q8_0} \
     --threads 20 --window 1 --lookup 0 --top-probs 40 2> $OUT-$k.err > /dev/null
  echo "$OUT-$k: steps $(grep -c "^top " $OUT-$k.err)"
done

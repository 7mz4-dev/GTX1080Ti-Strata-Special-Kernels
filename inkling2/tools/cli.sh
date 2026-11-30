#!/bin/bash
# cli.sh IDS MAXNEW [engine args...]: the served engine switches, one CLI run; prints the speed line.
IDS=$1; N=$2; shift 2
E="STRATA_KQ_DENSE_SM60=1 STRATA_INK_FAST_CTRL=1 STRATA_INK_CTRL_SM60=1 STRATA_SLOTS_SM60=1 STRATA_INK_SPLIT_KEYS=32 STRATA_P100_GEMV=1 STRATA_SLOTS_PASSES=1 STRATA_KQ_TPR_SMALL=8 STRATA_INK_ATTN_Q8V=1"
env $E $CLI_ENV CUDA_VISIBLE_DEVICES=0 ${EXE:-/home/test/Inkling2-P100/src/build-sm60/strata-poly} --model /home/test/models-sata/inkling2/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --tokens @$IDS --max-new $N --max-context 32768 --kv q8_0 --threads 20 "$@" 2> ${ERR:-/dev/stderr} > ${OUT:-/dev/null}

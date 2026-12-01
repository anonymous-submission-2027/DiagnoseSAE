#!/bin/bash
# The three tasks with Qwen3.5-4B. Outputs go to results/moralization/qwen/<task>/{npz,results}; gemma's are untouched.
# QWEN_DIR = the Hugging Face checkpoint folder, for extraction (GPU) and ladders (CPU). Not a folder whose norm weight
# already holds 1 + w (the profile adds the 1): the ladders stop if the readout misses the stored logits.
# Usage: CORPUS=... QWEN_DIR=... bash run_qwen.sh extract | ladder   (ladders need the extraction's npz)
set -euo pipefail
: ${CORPUS:?set CORPUS to testset_LREC2026.json}
QWEN_DIR=${QWEN_DIR:?set QWEN_DIR to the Qwen/Qwen3.5-4B checkpoint folder}
export CORPUS MODEL_DIR=$QWEN_DIR
PY=${PY:-python}
DEV=${DEV:-cuda:0}
cd "$(dirname "$0")"
R=${RESULTS:-../../results/moralization/qwen}
X="--profile Qwen/Qwen3.5-4B --model-dir $QWEN_DIR --device $DEV"
run() { $PY -m diagnose_sae.cli "$@"; }

case ${1:?extract or ladder} in
extract)
  for t in binary foundations_document foundations_span; do
    mkdir -p $R/$t/logs
    run extract $t.yaml $X --out $R/$t > $R/$t/logs/extract.log 2>&1
  done
  $PY analysis/check_cache.py $R/foundations_span/npz $QWEN_DIR $DEV Qwen/Qwen3.5-4B > $R/foundations_span/logs/check_cache.log 2>&1
  ;;
ladder)
  for t in binary foundations_document foundations_span; do
    mkdir -p $R/$t/results
    run ladder $t.yaml --model-dir $QWEN_DIR --out $R/$t > $R/$t/results/ladder.log 2>&1
  done
  run ladder foundations_span.yaml --model-dir $QWEN_DIR --out $R/foundations_span --arms multi --single --out-name multi_single \
      > $R/foundations_span/results/multi_single.log 2>&1
  for arm in manual basic; do
    $PY analysis/genre_bacc.py --npz $R/binary/npz/$arm.npz --model-dir $QWEN_DIR --out $R/binary/results/${arm}_genre.json \
        > $R/binary/results/${arm}_genre.log 2>&1
  done
  S=$R/foundations_span
  { for arm in multi multi_q multi_qonly; do $PY analysis/localisation.py $S/npz $arm; done; } > $S/results/localisation_variants.txt
  $PY analysis/bundle_test.py $S > $S/results/bundle_test.log 2>&1     # reads $S/npz, writes $S/results/bundle/
  $PY analysis/bundle_test2.py $S > $S/results/bundle_test2.log 2>&1
  ;;
esac

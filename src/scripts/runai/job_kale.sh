#!/usr/bin/env bash
# KALE-Matching full pipeline on 4xH100: 100k prepare -> checks -> step-0 pool -> study -> train (repo defaults).
# Checks are diagnostics (logged, non-fatal; review before trusting results). Shared artifacts live in $RUNS/artifacts/full so the iRDM job can reuse the reference. Each stage is skipped if done (restart-safe).
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=${JOB_OUT:?}; mkdir -p $O; exec > >(tee -a $O/job.log) 2>&1
gpu_log $O/gpu_mem.csv
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
A=$RUNS/artifacts/full; mkdir -p $A
if [[ -s "$A/REF.txt" ]]; then
  REF=$(cat "$A/REF.txt")
else
  shopt -s nullglob
  refs=("$A"/*/reference.pt)
  if (( ${#refs[@]} == 0 )); then
    stage prepare
    "$PY" -m kale_matching.data.prepare --manifest "$MANIFEST" --out "$A"
    refs=("$A"/*/reference.pt)
  fi
  if (( ${#refs[@]} != 1 )); then echo "Set $A/REF.txt to the chosen reference"; exit 1; fi
  REF=${refs[0]}
  echo "$REF" > "$A/REF.txt"
fi
[[ -f "$REF" ]] || { echo "Missing reference: $REF"; exit 1; }
echo "REF=$REF"
[[ -e $A/text-check.json ]] || { stage conditioning; CUDA_VISIBLE_DEVICES=0 $PY -m kale_matching.data.check_features conditioning --reference $REF --out $A/text-check.json || echo CHECK_FAILED conditioning; } &
C1=$!
[[ -e $A/precision.json ]] || { stage precision; CUDA_VISIBLE_DEVICES=1 $PY -m kale_matching.data.check_features precision --reference $REF --out $A/precision.json || echo CHECK_FAILED precision; } &
C2=$!
[[ -e $A/pool.pt ]] || { stage pool; CUDA_VISIBLE_DEVICES=2 $PY -m kale_matching.data.pool --reference $REF --out $A/pool.pt; }
wait $C1 $C2  # never bare wait: gpu_log's nvidia-smi -l is also a background job
[[ -e $A/study/study.json ]] || { stage study; $PY -m kale_matching.train.study --reference $REF --pool $A/pool.pt --out $A/study; }
R=""; [[ -e $O/run/last.pt ]] && R=--resume
stage train $R
$PY -m torch.distributed.run --standalone --nproc-per-node=4 --module kale_matching.train --arm kale --reference $REF \
  --pool $A/pool.pt --study $A/study/study.json --out $O/run --tensorboard $TB_ROOT/$(basename $O) $R ${KALE_TRAIN_ARGS:-}  # e.g. "--target-ess 0.1" or "--arm mmd"
stage JOB_DONE

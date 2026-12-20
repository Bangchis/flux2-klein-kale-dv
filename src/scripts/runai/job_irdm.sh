#!/usr/bin/env bash
# Paper iRDM (arXiv 2607.02375, vita-epfl/RDM flux.yaml) on IRDM_GPUS (default 8) H100s: klein-4B full fine-tune, rollout 10240, 300 steps, save /20.
# env: JOB_OUT, IRDM_REF (panel_irdm merge ref dir), IRDM_MICRO (default 8), IRDM_SMOKE=1 -> 2 steps, then resume to 3, rollout 128.
# IRDM_ARGS: extra trainer flags, e.g. "--loss kale --lora --encoders inception mae siglip2 --shards ... --rollout 64" (smoke overrides rollout/steps).
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=${JOB_OUT:?}; mkdir -p $O; exec > >(tee -a $O/job.log) 2>&1
gpu_log $O/gpu_mem.csv
train() { $PY -m torch.distributed.run --standalone --nproc-per-node=${IRDM_GPUS:-8} --module kale_matching.train.irdm --reference ${IRDM_REF:?} \
  --microbatch ${IRDM_MICRO:-8} --out $O/run --tensorboard $TB_ROOT/$(basename $O) ${IRDM_ARGS:-} "$@"; }
if [[ ${IRDM_SMOKE:-0} == 1 ]]; then
  stage smoke_train; train --rollout 128 --steps 2 --save-every 2
  stage smoke_resume; train --rollout 128 --steps 3 --save-every 2 --resume
else
  resume=()
  if [[ -e "$O/run/last.pt" ]]; then
    resume=(--resume)
  elif [[ -d "$O/run" && -n "$(ls -A "$O/run")" ]]; then
    # A preemption before the first checkpoint leaves useful diagnostics.
    mv -- "$O/run" "$O/interrupted-$(date +%s)-$"
  fi
  stage train "${resume[@]}"
  train "${resume[@]}"
fi
stage JOB_DONE

#!/usr/bin/env bash
# Merge paper-iRDM shards -> official joint Nystrom bundles + pool.pt (rdm build_nystrom_reference, 0.25 x median, s_txt 1). env: JOB_OUT, PANEL_SHARDS.
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=${JOB_OUT:?}; mkdir -p $O; exec > >(tee -a $O/job.log) 2>&1
gpu_log $O/gpu_mem.csv
shopt -s nullglob
shards=("${PANEL_SHARDS:?}"/shard_*of08.pt)
n=${#shards[@]}
stage merge
REF=$(cat "$RUNS/artifacts/full/REF.txt")
$PY -m kale_matching.data.panel_reference --shards $PANEL_SHARDS --split "${REF%/*}/split.json" \
  --manifest $MANIFEST --out $O/ref --landmarks ${PANEL_LANDMARKS:-8192} ${PANEL_MERGE_ARGS:-} || { echo MERGE_FAILED; exit 1; }
stage JOB_DONE

#!/usr/bin/env bash
# One shard of the paper-iRDM encode (official rdm Battery + normalized SigLIP2 tau; 1 GPU). env: JOB_OUT (logs), PANEL_RANK, PANEL_WORLD, PANEL_SHARDS.
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=${JOB_OUT:?}; mkdir -p $O ${PANEL_SHARDS:?}; exec > >(tee -a $O/job.log) 2>&1
gpu_log $O/gpu_mem.csv
stage encode rank=${PANEL_RANK:?}/${PANEL_WORLD:?}
$PY -m kale_matching.data.encode_panel --manifest $MANIFEST --out $PANEL_SHARDS --rank $PANEL_RANK --world $PANEL_WORLD --batch 32 || { echo ENCODE_FAILED; exit 1; }
stage JOB_DONE

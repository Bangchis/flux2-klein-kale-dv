#!/usr/bin/env bash
# Dry run by default. Pass --submit after KIND to submit, then optional site-specific RunAI flags.
set -euo pipefail
kind=${1:?smoke|kale|irdm|eval|official|panel|panelmerge}
shift
submit=0
if [[ ${1:-} == --submit ]]; then submit=1; shift; fi
S=$(cd "$(dirname "$0")" && pwd)
: "${RUNS:?set the absolute data and run root}" "${RUNAI_PROJECT:?}" "${RUNAI_IMAGE:?}"
stamp=$(date -u +%m%d%H%M%S)
entry="$S/job_$kind.sh"
mode=(training standard submit)
out_key=JOB_OUT
extra=()
case "$kind" in
  smoke)
    mode=(workspace submit)
    gpus=4; entry="$S/smoke.sh"; out_key=SMOKE_OUT; out="$RUNS/smoke_$stamp" ;;
  kale)
    gpus=4; out="$RUNS/kale_${KALE_TAG:-base}_$stamp"
    [[ ${KALE_WS:-0} == 1 ]] && mode=(workspace submit)
    extra=(-e "KALE_TRAIN_ARGS=${KALE_TRAIN_ARGS:-}") ;;
  irdm)
    gpus=${IRDM_GPUS:-8}; tag=${IRDM_TAG:-}full
    [[ ${IRDM_WS:-0} == 1 ]] && mode=(workspace submit)
    [[ ${IRDM_SMOKE:-0} == 1 ]] && tag=${IRDM_TAG:-}smoke
    out=${IRDM_OUT:-$RUNS/irdm_paper_${tag}_$stamp}
    extra=(-e "IRDM_REF=${IRDM_REF:?panel reference directory}" -e "IRDM_SMOKE=${IRDM_SMOKE:-0}"
           -e "IRDM_MICRO=${IRDM_MICRO:-8}" -e "IRDM_GPUS=$gpus" -e "IRDM_ARGS=${IRDM_ARGS:-}") ;;
  eval)
    gpus=1; out="$RUNS/eval_${EVAL_TAG:?}_$stamp"
    extra=(-e "EVAL_ROWS=${EVAL_ROWS:?}" -e "EVAL_BOOTSTRAP=${EVAL_BOOTSTRAP:-0}") ;;
  official)
    gpus=${OFFICIAL_GPUS:-2}; out=${OFFICIAL_OUT:-$RUNS/official_${EVAL_TAG:?}_$stamp}
    extra=(-e "OFFICIAL_ROW=${OFFICIAL_ROW:?}" -e "OFFICIAL_SUBSET=${OFFICIAL_SUBSET:-1}"
           -e "BENCH_SETUP=${BENCH_SETUP:?external scorers}") ;;
  panel|panelmerge)
    gpus=1; extra=(-e "PANEL_SHARDS=${PANEL_SHARDS:-$RUNS/panel_irdm/shards}")
    if [[ $kind == panel ]]; then
      out="$RUNS/panel_irdm/encode_r${PANEL_RANK:?}_$stamp"
      extra+=(-e "PANEL_RANK=$PANEL_RANK" -e PANEL_WORLD=8)
    else
      entry="$S/job_panel_merge.sh"; out="$RUNS/panel_irdm/merge_$stamp"
      extra+=(-e "PANEL_MERGE_ARGS=${PANEL_MERGE_ARGS:-}")
    fi ;;
  *) echo "Unknown job $kind" >&2; exit 1 ;;
esac

for key in PY RDM_ROOT FD_LOSS_ROOT TB_ROOT MANIFEST EVAL_PY EVAL_ACCELERATE HF_HOME HF_HUB_OFFLINE TORCH_HOME DREAMSIM_CACHE_DIR; do
  if [[ -n ${!key:-} ]]; then extra+=(-e "$key=${!key}"); fi
done
name=${RUNAI_JOB_NAME:-kale-$kind-${PANEL_RANK:-0}-$stamp}
cmd=("${RUNAI:-runai}" "${mode[@]}" "$name" -p "$RUNAI_PROJECT" --image "$RUNAI_IMAGE"
     -g "$gpus" --large-shm --run-as-user --backoff-limit 1
     -e "RUNS=$RUNS" -e "$out_key=$out" "${extra[@]}" "$@" --command -- /bin/bash "$entry")
printf '%q ' "${cmd[@]}"; echo
if (( ! submit )); then exit 0; fi
if [[ -z ${OFFICIAL_OUT:-}${IRDM_OUT:-} && -e $out ]]; then echo "Output exists: $out" >&2; exit 1; fi
mkdir -p "$out"
printf '%q ' "${cmd[@]}" > "$out/launch_$stamp.sh"
"${cmd[@]}"

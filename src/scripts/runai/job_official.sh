#!/usr/bin/env bash
# Official metrics (HPSv2.1+PickScore/IR aux, HPSv3, IR Table-1, DPG, GenEval) for one kale_matching row at 512, seed 42.
# Gen: our model on all GPUs (official prompt sets/layouts). Score: unchanged official scorers, 4 groups spread over GPUs.
# Resume-safe: existing PNGs and *_scores.json are skipped. env: JOB_OUT, OFFICIAL_ROW, OFFICIAL_LIMIT (0 = full), OFFICIAL_SUBSET=1 (fixed-stride ~3.7k-image subset).
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=${JOB_OUT:?}; F=$O/full; mkdir -p $F; exec > >(tee -a $O/job.log) 2>&1
gpu_log $O/gpu_mem.csv
ROW=${OFFICIAL_ROW:?}; LIMIT=${OFFICIAL_LIMIT:-0}; TAG=$(basename $O)
SETUP=${BENCH_SETUP:?set BENCH_SETUP to the external scorer directory}
SUBSET=(); ALLOW_MISSING=()
if [[ ${OFFICIAL_SUBSET:-1} == 1 ]]; then SUBSET=(--subset); ALLOW_MISSING=(--allow_missing); fi
W=$(nvidia-smi -L | wc -l); echo "row=$ROW gpus=$W limit=$LIMIT"
export POOL=$RUNS/artifacts/full/pool.pt
( source $SETUP/common.env; export HPSV2_BENCHMARK_DIR HPSV3_BENCH_DIR IR_JSON DPG_CSV GENEVAL_METADATA; env | grep -E "^(HPSV2_BENCHMARK_DIR|HPSV3_BENCH_DIR|IR_JSON|DPG_CSV|GENEVAL_METADATA)=" ) > $O/bench_sources.env
set -a; source $O/bench_sources.env; set +a

stage gen
P=()
for r in $(seq 0 $((W-1))); do
  CUDA_VISIBLE_DEVICES=$r PYTHONPATH=$PYTHONPATH:$SETUP/eval:$SETUP $PY $SCRIPTS/official_gen.py "$ROW" $F $r $W --limit $LIMIT "${SUBSET[@]}" > $O/gen_rank$r.log 2>&1 &
  P+=($!)
done
GEN_OK=1; for p in "${P[@]}"; do wait $p || GEN_OK=0; done
grep -h "GEN_DONE\|Error\|Traceback" $O/gen_rank*.log | sort | uniq -c || true
[[ $GEN_OK == 1 ]] || { echo "GEN_FAILED (see gen_rank*.log)"; exit 1; }

stage score
score() {  # group gpu
  local G=$1 GPU=$2
  (
    unset HF_HOME HF_HUB_CACHE TORCH_HOME XDG_CACHE_HOME PYTHONPATH
    source $SETUP/common.env
    export CUDA_VISIBLE_DEVICES=$GPU HPS_ROOT=$ABL_ROOT/cache/hpsv2 TMPDIR=/tmp/kale_${G}_$$ TRITON_CACHE_DIR=/tmp/kale_triton_${G}_$$
    export PYTHONNOUSERSITE HF_HOME HF_HUB_CACHE TORCH_HOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE MODELSCOPE_CACHE MPLCONFIGDIR
    mkdir -p $TMPDIR $TRITON_CACHE_DIR
    PS=${EVAL_PY:-python}
    AS=${EVAL_ACCELERATE:-accelerate}
    PP=$SETUP:$SETUP/trainers:$CODE_ROOT; PORT=$((36000 + RANDOM % 2000))
    run() { echo "[score $G] $*"; PYTHONPATH=$PP "$@" || { echo "SCORE_FAILED $G"; exit 1; }; }
    case $G in
      hps)
        [[ -f $F/hpsv2/hpsv2_scores.json ]] || run $PYTHON $SETUP/eval/score_hpsv2_batched_imgscore.py --output_dir $F/hpsv2 \
          --hps_version v2.1 --hps_ckpt $HPSV2_CKPT --batch_size 64 --output_json_name hpsv2_scores.json --tag ${TAG}_hpsv2
        [[ -f $F/metrics_hpsv2_pref/summary.json ]] || run $PS $CODE_ROOT/score_s34_benchmark_metrics.py --benchmark hpsv2 \
          --metrics pickscore imagereward --model A=$F/hpsv2 --output-dir $F/metrics_hpsv2_pref --batch-size 8 --cache-dir $HF_HOME --tag ${TAG}_pref ;;
      hpsv3)
        [[ -f $F/hpsv3/hpsv3_scores.json ]] || run $PS $SETUP/eval/score_metrics_ddmd_local.py --benchmark hpsv3 --output_dir $F/hpsv3 --tag ${TAG}_hpsv3 ;;
      irge)
        [[ -f $F/ir/ir_scores.json ]] || run $PS $SETUP/eval/score_metrics_ddmd_local.py --benchmark ir --output_dir $F/ir --tag ${TAG}_ir
        [[ -f $F/geneval/geneval_scores.json ]] || run $AS launch --num_processes 1 --num_machines 1 --mixed_precision fp16 --main_process_port $PORT \
          $SETUP/eval/score_metrics_ddmd_local.py --benchmark geneval --output_dir $F/geneval --tag ${TAG}_geneval \
          --geneval_repo_path $GENEVAL_REPO_PATH --geneval_detector_path $GENEVAL_DETECTOR_PATH --geneval_python_bin $GENEVAL_PYTHON ;;
      dpg)
        [[ -f $F/dpg/dpg_scores.json ]] || { run $PS $SETUP/eval/tile_dpg_grids.py --dpg_csv $DPG_CSV --output_dir $F/dpg --limit $LIMIT --pic_num 4 \
          --resolution 512 --workers 8 --png_compress_level 1 "${ALLOW_MISSING[@]}"
          run $AS launch --num_processes 1 --num_machines 1 --mixed_precision fp16 --main_process_port $((PORT + 1)) \
          $SETUP/eval/score_metrics_ddmd_local.py --benchmark dpg --output_dir $F/dpg --tag ${TAG}_dpg \
          --dpg_csv $DPG_CSV --dpg_pic_num 4 --dpg_resolution 512 --mplug_ckpt $MPLUG_CKPT; } ;;
    esac
  ) > $O/score_$G.log 2>&1
}
i=0; P=()
for G in hps hpsv3 irge dpg; do
  score "$G" $((i % W)) &
  P+=($!)
  i=$((i+1))
  if (( i % W == 0 )); then
    for p in "${P[@]}"; do wait "$p"; done
    P=()
  fi
done
for p in "${P[@]}"; do wait "$p"; done
stage summary
$PY $SCRIPTS/official_summary.py $O "$ROW" $TB_ROOT
stage JOB_DONE

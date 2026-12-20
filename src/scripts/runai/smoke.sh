#!/usr/bin/env bash
# 4xH100 smoke: every pipeline stage at small size, then the two joint-kernel arms, then eval.
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=${SMOKE_OUT:?}; mkdir -p $O; exec > >(tee -a $O/smoke.log) 2>&1
gpu_log $O/gpu_mem.csv
nvidia-smi; df -h $REPO $RUNS | cat
run() { local t=$(date +%s); stage "$1"; shift; "$@"; local rc=$?; echo "### rc=$rc seconds=$(( $(date +%s) - t ))"; [[ $rc == 0 ]] || { echo SMOKE_FAILED; exit 1; }; }
SMOKE_MANIFEST="$(dirname "$MANIFEST")/smoke-$(basename "$O").jsonl"
head -n 1600 "$MANIFEST" > "$SMOKE_MANIFEST"
run prepare $PY -m kale_matching.data.prepare --manifest "$SMOKE_MANIFEST" --out $O/artifacts --holdout 100 --landmarks 256
REF=$(ls $O/artifacts/*/reference.pt | head -1); echo REF=$REF
CUDA_VISIBLE_DEVICES=0 $PY -m kale_matching.data.check_features conditioning --reference "$REF" --out "$O/text-check.json" || stage "Check the small-sample conditioning report" &
P1=$!
CUDA_VISIBLE_DEVICES=1 $PY -m kale_matching.data.check_features precision --reference "$REF" --out "$O/precision.json" || stage "Check encoder precision" &
P2=$!
CUDA_VISIBLE_DEVICES=2 run pool $PY -m kale_matching.data.pool --reference $REF --out $O/pool.pt --count 384
wait "$P1"
wait "$P2"
run study $PY -m kale_matching.train.study --reference $REF --pool $O/pool.pt --out $O/study --sizes 64 128 --holdout 128
T="$PY -m torch.distributed.run --standalone --nproc-per-node=4 --module kale_matching.train --reference $REF"
run train_kale $T --arm kale --pool $O/pool.pt --study $O/study/study.json --out $O/run_kale --steps 4 --tensorboard $TB_ROOT/smoke_kale
run train_mmd $T --arm mmd --pool $O/pool.pt --study $O/study/study.json --out $O/run_mmd --steps 2
CUDA_VISIBLE_DEVICES=0 run eval_kale $PY -m kale_matching.eval --checkpoint $O/run_kale/step-000004.pt --split val --reference $REF --pool $O/pool.pt --manifest "$SMOKE_MANIFEST" --out $O/eval_kale --bootstrap 0 &
E1=$!
wait "$E1"
stage SMOKE_DONE

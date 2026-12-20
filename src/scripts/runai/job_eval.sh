#!/usr/bin/env bash
# Fast val eval (FD/KID DINOv2, no bootstrap) of EVAL_ROWS (comma-separated: teacher25|initial|four-step|step-*.pt) on 1 GPU; logs eval/* to TB.
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=${JOB_OUT:?}; mkdir -p $O; exec > >(tee -a $O/job.log) 2>&1
gpu_log $O/gpu_mem.csv
REF=$(cat $RUNS/artifacts/full/REF.txt)
failed=0
for ROW in ${EVAL_ROWS//,/ }; do
  stage eval $ROW
  if $PY -m kale_matching.eval --checkpoint $ROW --split val --reference $REF --pool $RUNS/artifacts/full/pool.pt \
       --manifest $MANIFEST --out $RUNS/eval_val --bootstrap ${EVAL_BOOTSTRAP:-0} | tee $O/last.out; then
    M=$(tail -1 $O/last.out); echo "$M" >> $O/metrics_paths.txt
    $PY $SCRIPTS/eval_to_tb.py "$M" $TB_ROOT
  else echo "EVAL_FAILED $ROW"; failed=1; fi
done
if (( failed )); then exit 1; fi
stage JOB_DONE

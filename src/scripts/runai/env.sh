# Shared job settings. Use absolute paths visible inside each pod.
export SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO="${REPO:-$(cd "$SCRIPTS/../../.." && pwd)}"
export RUNS="${RUNS:?set RUNS to the experiment storage root}"
export TB_ROOT="${TB_ROOT:-$RUNS/tensorboard}"
export PY="${PY:-python}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO/src:${RDM_ROOT:-$REPO/../RDM}${PYTHONPATH:+:$PYTHONPATH}"
export FD_LOSS_ROOT="${FD_LOSS_ROOT:-$REPO/../FD-Loss}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MANIFEST="${MANIFEST:-$RUNS/artifacts/cache-index.jsonl}"
cd "$REPO"
stage() { echo "=== [$(date -u +%FT%TZ)] $*"; }
gpu_log() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -l 10 > "$1" 2>&1 &
  monitor_pid=$!
  trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
}

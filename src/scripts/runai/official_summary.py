"""Summarize one official-metrics root (O/full/<bench>) to O/summary.json and log eval/official_* to TensorBoard.
usage: official_summary.py O ROW TB_ROOT   (same TB run/step mapping as eval_to_tb.py)
"""
import json
import re
import sys
from pathlib import Path


def rj(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def val(obj, *keys):
    for k in keys:
        if isinstance(obj, dict) and isinstance(obj.get(k), (int, float)):
            return obj[k]
    return None


def dig(obj, *keys):
    for k in keys:
        obj = obj.get(k) if isinstance(obj, dict) else None
    return obj


O, row, tb = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
F = O / "full"
pref = rj(F / "metrics_hpsv2_pref" / "summary.json")
m = {
    "hpsv2_1": val(rj(F / "hpsv2" / "hpsv2_scores.json"), "hps_mean", "overall", "mean"),
    "hpsv3": val(rj(F / "hpsv3" / "hpsv3_scores.json"), "overall", "mean", "hpsv3_mean"),
    "image_reward": val(rj(F / "ir" / "ir_scores.json"), "overall", "mean", "image_reward_mean"),
    "geneval": val(rj(F / "geneval" / "geneval_scores.json"), "overall", "overall_score", "score"),
    "dpg": val(rj(F / "dpg" / "dpg_scores.json"), "overall", "overall_score", "mean"),
    "pickscore_hpsv2_aux": dig(pref, "metrics", "pickscore", "per_model", "A", "mean"),
    "imagereward_hpsv2_aux": dig(pref, "metrics", "imagereward", "per_model", "A", "mean"),
}
(O / "summary.json").write_text(json.dumps({"row": row, "metrics": m}, indent=2))
print(json.dumps({"row": row, **m}))

from torch.utils.tensorboard import SummaryWriter
hit = re.search(r"step-(\d+)\.pt$", row)
run, step = (Path(row).parent.parent.name, int(hit.group(1))) if hit else (f"eval_{row}", 0)
w = SummaryWriter(str(tb / run))
for k, v in m.items():
    if v is not None:
        w.add_scalar(f"eval/official_{k}", v, step)
w.close()

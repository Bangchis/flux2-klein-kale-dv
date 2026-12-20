"""Log one kale_matching.eval metrics.json to TensorBoard: ckpt rows -> <tb>/<run_dir>/eval/* at the ckpt step; baselines -> <tb>/eval_<label>."""
import json, re, sys
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

m = json.loads(Path(sys.argv[1]).read_text())
ck = m["checkpoint"]
hit = re.search(r"step-(\d+)\.pt$", ck)
if hit:
    run, step = Path(ck).parent.parent.name, int(hit.group(1))
else:
    run, step = f"eval_{ck}", 0
w = SummaryWriter(str(Path(sys.argv[2]) / run))
for name, v in m["scores"].items():
    w.add_scalar(f"eval/{name}", v["value"], step)
for name, v in m["teacher_floor"].items():
    if name != "n_per_side":
        w.add_scalar(f"eval/teacher_floor_{name}", v, step)
w.close()
print("TB", run, step, {k: round(v["value"], 4) for k, v in m["scores"].items()})

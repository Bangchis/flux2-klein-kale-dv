"""Evaluate exported pMF-H weights with the pinned RDM banks and paired class/noise."""
import argparse
from pathlib import Path

import torch

from kale_matching.data.artifacts import read, write
from kale_matching.models.transfer import ImageNetStudent


@torch.no_grad()
def main():
    from rdm.eval.imagenet_eval import load_eval_banks, render_class_conditional
    from rdm.eval.mmd_r14 import mmd_r14
    from rdm.eval.sw_r14 import sw_r14
    from rdm.eval.panel import panel_names, heldout_names
    from rdm.eval.pickscore_eval import PickScorer, head_to_head_winrate, mean_pickscore
    from rdm.data.prompts import imagenet_class_prompts_torchvision
    from rdm.representation.battery import Battery
    from rdm.representation.registry import by_name

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--banks", type=Path, required=True, help="RDM data/fid_stats")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--samples", type=int, default=16384)
    p.add_argument("--pairs", type=int, default=4000)
    a = p.parse_args()
    if min(a.batch, a.samples, a.pairs) < 1:
        p.error("Positive batch and sample counts required")
    data = read(a.checkpoint)
    student = ImageNetStudent(torch.device("cuda"), data["config"]["base"], 0)
    render = dict(num_classes=1000, batch=a.batch, device="cuda")
    base, classes = render_class_conditional(student.generator, a.pairs, **render, seed=1, return_labels=True)
    student.net.load_state_dict(data["model"], strict=True)
    generated = render_class_conditional(student.generator, a.samples, **render, seed=0)
    pairs, labels = render_class_conditional(student.generator, a.pairs, **render, seed=1, return_labels=True)
    if not torch.equal(classes, labels):
        raise RuntimeError("Class sequence changed")
    del student, data
    names = imagenet_class_prompts_torchvision()
    prompts = [names[int(y)] for y in labels]
    scorer = PickScorer()
    pick = mean_pickscore(scorer, pairs, prompts, a.batch)
    wins = head_to_head_winrate(scorer, pairs, base, prompts, a.batch)
    del scorer, base, pairs
    banks = a.banks / "bundles"
    train, val, rff, floors = load_eval_banks(str(banks / "eval_rff"), str(banks / "eval_sw"),
                                             str(a.banks / "mmdr14_val_floors.json"))
    features = {}
    for name in panel_names():
        if any(name not in group for group in (train, val, rff, floors)):
            raise ValueError(f"Missing RDM eval bank for {name}")
        if min(len(train[name]), len(val[name])) < a.samples:
            raise ValueError(f"Insufficient real samples for {name}")
        tower = Battery([by_name(name)], "cuda").eval()
        features[name] = torch.cat([tower(chunk.cuda())[name].float().cpu() for chunk in generated.split(a.batch)])
        del tower
    sw = sw_r14(features, train, val)
    mmd = mmd_r14(features, rff, floors)
    held = [sw["per_encoder"][n] for n in heldout_names()]
    write(a.out, dict(checkpoint=str(a.checkpoint), samples=a.samples, pairs=a.pairs, pickscore=pick,
                      win_rate=wins, sw=sw, mmd=mmd, sw_heldout=sum(held) / len(held)))


if __name__ == "__main__":
    main()

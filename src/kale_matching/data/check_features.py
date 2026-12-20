"""T6 precision on real LoRA gradients, or T7 caption-permutation diagnostics."""
import argparse
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F

from kale_matching.kernel import Kernel, build_kernel, feature_bank
from kale_matching.models.features import ImageFeatures
from kale_matching.models.student import BASE, Student
from kale_matching.train.losses import student_loss

from .artifacts import read, write


def reweight(z, text_dim, weight, order=None):
    # The three unit image blocks have combined norm sqrt(3) before the final normalization.
    img = F.normalize(z[:, :-text_dim], dim=1) * 3**.5
    text = F.normalize(z[:, -text_dim:], dim=1)
    if order is not None:
        text = text[order]
    return F.normalize(torch.cat([img, weight * text], dim=1), dim=1)


@torch.no_grad()
def condition(bank, device, sizes=(1024, 4096, 8192), draws=5, seed=535):
    td = bank["text"].shape[1]
    if bank["feature_config"]["text_weight"] <= 0:
        raise ValueError("Prepare a bank with nonzero text weight before this diagnostic")
    result = []
    for w in (.5, 1., 2.):
        rng = torch.Generator().manual_seed(seed)
        ref = reweight(bank["train_z"], td, w)
        dev = reweight(bank["dev_z"], td, w)
        art = build_kernel(ref.to(device), len(bank["kernel"]["landmarks"]), seed=bank["landmark_seed"])
        k = Kernel(art, device)
        for split, data in (("train", ref), ("dev", dev)):
            for n in sizes:
                if n > len(data):
                    continue
                null, shuffled = [], []
                for _ in range(draws):
                    idx = torch.randperm(len(data), generator=rng)[:n]
                    sample = data[idx]
                    # Independent row permutation preserves each marginal, changes their pairing.
                    wrong = reweight(sample, td, w, torch.randperm(n, generator=rng))
                    for batch, out in ((sample, null), (wrong, shuffled)):
                        diff = feature_bank(k, batch).mean(0) - k.mean
                        out.append(diff.square().sum().item())
                avg, sd = statistics.mean(null), statistics.stdev(null)
                score = statistics.mean(shuffled)
                result.append(dict(split=split, n=n, w_txt=w, null_mmd2=avg, null_sd=sd,
                                   shuffled_mmd2=score, passed=score > avg + 3 * sd))
    return result


def precision(bank, device, batch, base, sigma):
    student = Student(device, base=base, seed=0, sigma=sigma)
    enc = ImageFeatures(device)
    cfg = bank["feature_config"]
    captions = bank["captions"][:batch]
    txt = bank["text"][:batch].to(device)
    seeds = list(range(batch))
    kernel = Kernel(bank["kernel"], device)
    with torch.no_grad():
        student.net.disable_adapters()
        try:
            no_adapter = student(captions, seeds)
        finally:
            student.net.enable_adapters()
        initial = student(captions, seeds)
        max_error = (initial - no_adapter).abs().max().item()
        witness = kernel.features(enc(initial, txt, cfg["text_weight"])).mean(0) - kernel.mean
    features, gradients = [], []
    for fp32 in (True, False):
        enc.fp32 = fp32
        rgb = student(captions, seeds)
        z = enc(rgb, txt, cfg["text_weight"])
        loss = student_loss(kernel, z, witness, local_batch_size=len(z))
        grad = torch.autograd.grad(loss, student.parameters())
        features.append(z.detach().float().cpu())
        gradients.append(torch.cat([g.detach().float().cpu().reshape(-1) for g in grad]))
    fcos = F.cosine_similarity(*features, dim=1).mean().item()
    gcos = F.cosine_similarity(*gradients, dim=0).item()
    return dict(feature_cosine=fcos, lora_gradient_cosine=gcos, step0_pixel_max_abs=max_error,
                bf16_pass=fcos >= .999 and gcos >= .98, step0_pass=max_error == 0.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", choices=["precision", "conditioning"])
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--base", default=BASE)
    p.add_argument("--sigma", type=float, default=1.)
    a = p.parse_args()
    bank = read(a.reference)
    if a.test == "precision":
        report = precision(bank, a.device, a.batch, a.base, a.sigma)
        passed = report["bf16_pass"] and report["step0_pass"]
    else:
        rows = condition(bank, a.device)
        chosen = next((w for w in (1., .5, 2.) if any(r["w_txt"] == w for r in rows)
                       and all(r["passed"] for r in rows if r["w_txt"] == w)), None)
        report = dict(rows=rows, chosen=chosen)
        passed = chosen is not None
    write(a.out, report)
    print(a.out, report if a.test == "precision" else report["chosen"])
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

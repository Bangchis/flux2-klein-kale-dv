"""Merge panel shards into the paper iRDM joint Nystrom references (`rdm.refprep.build_joint_reference`, the
FLUX geall recipe): per encoder sigma_img = 0.25 x median(image features), beta = sigma_img / s_txt (s_txt = 1,
text weight 1), joint = [phi | beta * tau], `build_nystrom_reference` with M landmarks. Train split only.
Also writes the generator prompt pool (train captions, row-aligned tau) that the iRDM trainer samples."""
import argparse
import json
from pathlib import Path

import torch

from kale_matching.data.cache import manifest

from .artifacts import digest, write


def load_shards(directory):
    return [torch.load(f, map_location="cpu", weights_only=True, mmap=True)
            for f in sorted(Path(directory).glob("shard_*.pt"))]


def shard_positions(shards, rows):
    """Positions of manifest `rows` in the concatenated shards."""
    if not shards:
        raise ValueError("No panel shards found")
    order = torch.cat([s["indices"] for s in shards])
    if not len(order) or (order < 0).any() or (rows < 0).any() or (rows > order.max()).any():
        raise ValueError("Missing or invalid manifest rows in panel shards")
    if len(set(order.tolist())) != len(order):
        raise ValueError("Duplicate rows across shards")
    pos = torch.full((int(order.max()) + 1,), -1, dtype=torch.long)
    pos[order] = torch.arange(len(order))
    if (pos[rows] < 0).any():
        raise ValueError("Missing training rows in panel shards")
    return pos[rows]


def image_rows(shards, positions, name):
    return torch.cat([s["image"][name] for s in shards])[positions].float()


@torch.no_grad()
def main():
    from rdm.compare.median_heuristic import median_bandwidth
    from rdm.compare.reference_math import build_nystrom_reference
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", required=True, type=Path)
    p.add_argument("--split", required=True, type=Path, help="split.json of the existing reference (same rows)")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--landmarks", type=int, default=8192)
    p.add_argument("--sigma-scale", type=float, default=0.25)
    p.add_argument("--s-txt", type=float, default=1.)
    p.add_argument("--median-subsample", type=int, default=10000)
    p.add_argument("--kmeans-iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    shards = load_shards(a.shards)
    split_info = json.loads(a.split.read_text())
    rows = torch.tensor(split_info["split"]["train"])
    train = shard_positions(shards, rows)
    tau = torch.cat([s["text"] for s in shards])[train]
    names = shards[0]["encoders"]
    for block in shards:
        if block["encoders"] != names or block.get("bf16") != shards[0].get("bf16"):
            raise ValueError("Different encoder lists or precision across shards")
        if block.get("manifest_hash", split_info["manifest_hash"]) != split_info["manifest_hash"]:
            raise ValueError("Shards and split use different manifests")
    config = dict(encoders=names, text_tower=shards[0]["text_tower"], sigma_scale=a.sigma_scale, s_txt=a.s_txt,
                  landmarks=a.landmarks, median_subsample=a.median_subsample, kmeans_iters=a.kmeans_iters,
                  fit_n=200000, krr_n=100000, jitter=1e-6, seed=a.seed, manifest_hash=split_info["manifest_hash"])
    if "bf16" in shards[0]:
        config["bf16"] = shards[0]["bf16"]
    directory = a.out / digest(dict(config=config, split=split_info["split"]))[:16]
    records = manifest(a.manifest)
    if digest(records) != split_info["manifest_hash"]:
        raise ValueError("Manifest does not match the reference split")
    captions = [r["caption"] for r in records]
    write(directory / "pool.pt", dict(rows=rows, captions=[captions[i] for i in rows.tolist()], tau=tau))
    summary = {}
    for n in names:
        phi = image_rows(shards, train, n)
        torch.manual_seed(a.seed)
        sigma_img = median_bandwidth(phi.cuda(), max_subsample=a.median_subsample) * a.sigma_scale
        beta = sigma_img / a.s_txt
        joint = torch.cat([phi, beta * tau], dim=1)
        bundle = build_nystrom_reference(joint, sigma_img, n_landmarks=a.landmarks, fit_n=200000,
                                         kmeans_iters=a.kmeans_iters, krr_n=100000, seed=a.seed, jitter=1e-6)
        bundle.update(sigma_scale=a.sigma_scale, s_txt=a.s_txt, beta=beta, d_img=phi.shape[1], d_txt=tau.shape[1])
        write(directory / f"{n}_joint_M{a.landmarks}.pt", bundle)
        summary[n] = dict(d_img=phi.shape[1], sigma=sigma_img, beta=beta, k_rr=bundle["k_rr"],
                          img_norm=phi.norm(dim=1).median().item())
        print(n, summary[n], flush=True)
    write(directory / "panel.json", dict(config=config, train_rows=len(train), encoders=summary, split=str(a.split)))
    print("PANEL_DONE", directory)
    (a.out / "PANEL.txt").write_text(str(directory.resolve()), encoding="utf-8")


if __name__ == "__main__":
    main()

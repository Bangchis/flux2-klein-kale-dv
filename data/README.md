# Teacher cache and reference locations

The December runs used **100,000 cached 512 × 512 endpoints** from a 25-step teacher, with the original captions. The data owner stores them on an external filesystem. Access requires the owner's mount and local value of `RUNS`. The handoff supplies relative locations and IDs. A public download URL was unavailable.

| Resource | Location on the run mount |
| --- | --- |
| Teacher manifest | `$RUNS/artifacts/cache-index.jsonl` |
| Teacher shards | Resolve each manifest entry's `shard` relative to the manifest directory |
| Joint reference | `$RUNS/artifacts/full/REF.txt` contains the path to `reference.pt` |
| Split and provenance | `split.json` beside `reference.pt` |
| Joint step-zero features | `$RUNS/artifacts/full/pool.pt` |
| Study | `$RUNS/artifacts/full/study/study.json` |
| Per-encoder features | `$RUNS/panel_irdm/shards/shard_*of08.pt` |
| Panel σ scale 0.25 | `$RUNS/panel_irdm/merge_12010229/ref/6c9b89c3b4d6f87c` |
| Panel σ scale 1 | `$RUNS/panel_irdm/merge_12050245/ref/a8d5f76c6bf0a03e` |
| Panel σ scale 2 | `$RUNS/panel_irdm/merge_12060045/ref/7a25934dd8da496a` |

Each panel directory holds `panel.json`, a caption pool with aligned SigLIP2 text features (`pool.pt`) and one `<encoder>_joint_M8192.pt` per encoder. The joint trainer's pool contains generated features. The two pool formats have different roles. Use the joint pool for the shared evaluation harness.

The split groups normalized captions. It assigns 92,500 rows to training and 2,500 each to dev, validation and test. Reported identifier prefixes are `c487e98f` for the reference and `f3560f1a` for the split. Only training rows supply landmarks, bandwidths and prompts for student updates.

## Using another mount or cache

Set `RUNS` in the shell on the training host. For a local mirror, place the mounted data under `data/local` and set `export RUNS="$PWD/data/local"`. Git ignores local files here by default.

[manifest.example.jsonl](manifest.example.jsonl) shows synthetic shard records. Replace paths, keys, layout and captions with those from the source. Plain image entries can use `{"caption":"a green bowl","image":"images/0001.png"}`. A different manifest or split requires rebuilding the corresponding reference and pools. See [preparation commands](../docs/training.md#prepare-the-cache).

# Working on KALE-DV

Install with `python -m pip install -e .` from the root or add `src` to `PYTHONPATH`. The [README](README.md) pins the external RDM checkout for the panel trainer and CPU tests.

- The per-encoder experiment starts in `src/kale_dv/train/irdm.py`. Follow `panel_critic.py` for sharded FIFO witnesses, or `irdm_loss` for the fresh-rollout loss.
- The original joint-kernel experiment starts in `src/kale_dv/train/loop.py`. Rank zero owns that FIFO. The panel trainer assigns each encoder to a rank.
- Both paths use `train/critic.py` for the solve and ESS controller, `train/losses.py` for the DV objective and `models/sampling.py` for differentiable one-step generation. A student update sees the previous witness. Refresh the FIFO after scoring fresh samples.
- Check both evaluation and resume checkpoints. Panel runs also save a per-rank optimizer shard. Keep launch-specific settings in the environment.
- `result/*.csv` records the 2026-12-06 handoff. Preserve missing measurements as empty cells. The [experiment record](docs/experiments.md) maps run names to artifacts.

Run `python -m unittest discover -s src/tests -v`. The fixtures cover the two trainers, Gloo, resuming and evaluation. Use `python src/scripts/plot_results.py` after editing the reported data.

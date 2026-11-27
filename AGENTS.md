# Working on KALE-DV

`kale_dv/train/loop.py` shows a full iteration. Follow `update_student` into `train/step.py` for backprop, then `fit_critic` into `train/critic.py` for the next witness. The [README](README.md) maps other changes to files and gives the experiment commands.

- Change the one-step FLUX path in `kale_dv/models/sampling.py`. Training, the step-zero pool and student evaluation all call it through `Student`.
- Change the mathematical objectives in `kale_dv/train/losses.py`. The critic maximizes its objective. The student minimizes the frozen witness on fresh images.
- Rank zero owns the global FIFO. Every rank uses the same critic for a student update. After the update, rank zero inserts the gathered features and fits the next critic.
- For checkpoint changes, check both `step-*.pt` (evaluation) and `last.pt` (resume) in `kale_dv/train/checkpoints.py`.

Run `python -m unittest discover -s tests -v` from the repository root. CPU fixtures cover training, distributed updates, resume and evaluation. The full FLUX experiment also requires CUDA, model weights and a teacher cache.

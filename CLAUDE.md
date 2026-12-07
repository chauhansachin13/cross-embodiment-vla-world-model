# CLAUDE.md: rules for building this project

Project: Cross-Embodiment VLA with a Latent World Model.
Author: Sachin Chauhan (M.Tech CSE, NIT Warangal).

Read README.md and PLAN.md before working. Build the project stage by stage, in the order PLAN.md gives.

## Rules

1. **No invented numbers.** Every number in README.md or `results/` comes from a logged run and is produced by `scripts/make_tables.py`. If a stage is not finished, the README says so. Negative or null results are reported and explained, never hidden.
2. **Reproducible runs.** Each run saves its resolved config, training seed, git commit, LeRobot version and dataset revision next to its checkpoint. Seeds are set for Python, NumPy and PyTorch.
3. **Fair comparisons.** Compared runs use the same steps, batch size, learning-rate schedule, evaluation task list and number of evaluation episodes. Task lists live in `configs/tasks/` and are fixed before training.
4. **Closed-loop evaluation.** Success rate in the simulator is the main metric. Offline action error is only a debugging signal.
5. **Don't edit installed packages.** Pin LeRobot to one commit in `requirements.txt`. Extend SmolVLA by subclassing or wrapping inside `src/xvla/`.
6. **Platforms.** LIBERO is Linux-only, so provide Kaggle notebooks (`MUJOCO_GL=egl`) for LIBERO training and evaluation. Develop on macOS with PyTorch MPS (`--policy.device=mps`). Python 3.12 or newer.
7. **Tests.** Keep CPU-only unit tests in `tests/` for the action and state mapping, loss masking, weighted sampling and the world-model loss. They must not need a simulator or a GPU.
8. **Secrets.** Never commit tokens or keys (`HF_TOKEN`, `WANDB_API_KEY`, `.env`). `.env.example` holds placeholders only.
9. **Commits.** Make small commits, and commit and push after each step of a stage. Update the README status line when a stage finishes.

## Layout

- `src/xvla/data/mixed_embodiment.py`: two-robot dataset, action alignment and masks, weighted sampling
- `src/xvla/models/world_model_head.py`: latent future-prediction head and loss
- `src/xvla/models/embodiment.py`: robot conditioning strategies
- `src/xvla/eval/rollout.py`: closed-loop evaluation for LIBERO and Meta-World
- `configs/`: one config per experiment; `configs/tasks/` holds the fixed task lists
- `scripts/`: training, evaluation, table generation, scripted Meta-World episodes
- `results/`: tables and plots generated from logged runs
- `tests/`: CPU-only unit tests

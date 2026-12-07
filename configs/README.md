# configs

One YAML file per experiment (format in `src/xvla/config.py`). `datasets.yaml` pins the dataset
revisions every experiment must use.

- `stage0/`: the smoke-test configs (200 steps on 5 episodes per robot, one evaluation episode).

Task lists go in `configs/tasks/` and are fixed before any training run (from Stage 1).

# scripts

Run inside the notebook environment (see `docs/notebooks.md`), except `unpack_bundle.sh`, which runs
on the machine holding the repository.

- `setup_env.sh`: builds the Python 3.12 environment with LeRobot pinned to one commit, sets up
  headless rendering (EGL) and checks the GPU.
- `check_sims.py`: starts LIBERO and Meta-World headless and steps each once.
- `inspect_datasets.py`: describes both datasets at their pinned revisions (features, sizes, action
  ranges, gripper values) and checks the unit-test fixture rows against the real data.
- `train.py`: trains one experiment config with LeRobot's trainer and writes the run record,
  metrics and summary next to the checkpoint.
- `eval.py`: closed-loop evaluation of a trained run in its simulator.
- `collect_logs.py`: copies the small log files of a stage into `results/logs/`, builds the table and
  prints a checksummed bundle.
- `unpack_bundle.sh`: checks a bundle's SHA-256 and size, then unpacks it into `results/`.
- `make_tables.py`: builds `results/stage*.md` from `results/logs/`; `--check` compares instead.

Planned: `generate_metaworld_episodes.py` (scripted Meta-World episodes in LeRobot format).

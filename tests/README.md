# tests

CPU-only unit tests; they need no simulator and no GPU. GitHub Actions runs them on every push.

- `test_mapping.py`: action and state mapping into the shared layout and back, the masks, and the
  naive-padding slot collision, on real rows from both datasets (`fixtures/real_samples.json`).
- `test_config.py`: experiment configs use the pinned dataset revisions, turn into the right LeRobot
  arguments, and Meta-World policies see only the camera and robot state.
- `test_repro_and_logs.py`: seeding, run records and training-log parsing.
- `test_make_tables.py`: tables contain logged values only, and the committed tables match the
  committed logs.

Planned: loss masking, weighted sampling and the world-model loss.

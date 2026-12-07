# results

Tables generated from logged runs by `scripts/make_tables.py`; nothing here is typed by hand.

- `stage0.md`: Stage 0 setup and smoke tests (pipeline checks, not results).
- `logs/<stage>/`: the small log files each table is built from (run records, training metrics and
  summaries, evaluation summaries, dataset and simulator reports), copied out of the notebook by
  `scripts/collect_logs.py` and unpacked with `scripts/unpack_bundle.sh`.

GitHub Actions runs `python scripts/make_tables.py --check` on every push and fails if a table does
not match its logs.

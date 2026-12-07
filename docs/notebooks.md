# Running the notebooks on Colab (or Kaggle)

Every Python run of this project happens on a free Linux GPU notebook:

- LIBERO installs only on Linux.
- The Mac is kept for editing code and committing. Its disk is not used for datasets or
  checkpoints (the Meta-World MT50 dataset alone is 45.9 GB, because its images are stored
  inside the data files).

Each notebook clones this repository, builds a Python 3.12 environment with LeRobot pinned to one
commit (`scripts/setup_env.sh`), runs the unit tests, and then runs its stage's experiments. Every
command cell stops the notebook when its command fails, so a broken step is never followed by
runs that depend on it.

## Google Colab (used for this project)

1. Open the notebook straight from GitHub, for example
   `https://colab.research.google.com/github/chauhansachin13/cross-embodiment-vla-world-model/blob/main/notebooks/stage0_smoke_test.ipynb`
   (add `?authuser=N` to pick one of several signed-in Google accounts).
2. **Runtime → Change runtime type → T4 GPU → Save.** The notebooks ask for a T4 in their metadata,
   so this is usually already set.
3. **Runtime → Run all**, and accept Colab's warning that the notebook was not written by Google.

A free Colab session gives one T4 GPU and can stop early when the browser is idle or when usage
limits are reached, and its disk is wiped when it ends. From Stage 1, long training runs copy their
checkpoints out of the session (Google Drive or the Hugging Face Hub), and `scripts/train.py --resume`
continues a run from its last checkpoint in a new session.

## Kaggle (alternative)

1. Verify your phone number in your Kaggle account settings (needed for GPU and internet).
2. **Code → New Notebook**, then **File → Import Notebook** with the notebook's GitHub address.
3. In **Session options**, set **Accelerator: GPU T4 x2** and **Internet: on**, then **Run all**, or
   **Save Version → Save & Run All (Commit)** to run in the background (sessions stop after 12 hours).

## Bringing the logs back into the repository

The last cell of each notebook copies the small log files into `results/logs/<stage>/`, rebuilds
`results/<stage>.md` from them with `scripts/make_tables.py`, and prints them as one bundle:

```
===== BEGIN LOG BUNDLE stage0 sha256=<hash> bytes=<size> =====
<base64 lines>
===== END LOG BUNDLE stage0 =====
```

Copy the bundle, from the BEGIN line to the END line, into a file `bundle.txt` (other text around
it is ignored), then run this at the top of the repository:

```bash
scripts/unpack_bundle.sh bundle.txt
```

It decodes the bundle, checks that its size and SHA-256 match the BEGIN line, refuses any path that
would land outside `results/`, and only then unpacks it. This restores `results/logs/<stage>/` and `results/<stage>.md` exactly as the notebook wrote them.
After the commit is pushed, GitHub Actions runs `scripts/make_tables.py --check`, which fails if a
table does not match its logs.

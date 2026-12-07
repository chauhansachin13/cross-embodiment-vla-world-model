# Running the notebooks on Kaggle (or Colab)

Every Python run of this project happens on a free Linux GPU notebook:

- LIBERO installs only on Linux.
- The Mac is kept for editing code and committing. Its disk is not used for datasets or
  checkpoints (the Meta-World MT50 dataset alone is 45.9 GB, because its images are stored
  inside the data files).

Each notebook clones this repository, builds a Python 3.12 environment with LeRobot pinned to one
commit (`scripts/kaggle_setup.sh`), runs the unit tests, and then runs its stage's experiments.

## One-time Kaggle setup

Verify your phone number in your Kaggle account settings. Kaggle needs it before a notebook can
use a GPU or the internet.

## Running a notebook

1. On kaggle.com, open **Code → New Notebook**.
2. **File → Import Notebook**, and give the notebook's GitHub address, for example
   `https://github.com/chauhansachin13/cross-embodiment-vla-world-model/blob/main/notebooks/stage0_smoke_test.ipynb`.
3. In the right-hand panel (**Session options**), set **Accelerator: GPU T4 x2** and **Internet: on**.
4. **Run all** to watch it live, or **Save Version → Save & Run All (Commit)** to let it run in the
   background. A Kaggle session stops after 12 hours, so every notebook is sized to finish well
   inside that, and long training runs save checkpoints that `scripts/train.py --resume` can continue.

On Colab: **File → Open notebook → GitHub**, paste the same address, choose a T4 GPU under
**Runtime → Change runtime type**, then **Run all**. The notebooks detect Colab and write to `/content`.

## Bringing the logs back into the repository

The last cell of each notebook copies the small log files into `results/logs/<stage>/`, rebuilds
`results/<stage>.md` from them with `scripts/make_tables.py`, and prints them as one bundle:

```
===== BEGIN LOG BUNDLE stage0 sha256=<hash> bytes=<size> =====
<base64 lines>
===== END LOG BUNDLE stage0 =====
```

Copy only the base64 lines into a file `bundle.txt`, then decode it and check its hash:

```bash
base64 -d < bundle.txt > bundle.tgz
```

```bash
shasum -a 256 bundle.tgz
```

The printed hash must equal the `sha256` on the BEGIN line. Then unpack it at the top of the repository:

```bash
tar -xzf bundle.tgz -C results
```

This restores `results/logs/<stage>/` and `results/<stage>.md` exactly as the notebook wrote them.
After the commit is pushed, GitHub Actions runs `scripts/make_tables.py --check`, which fails if a
table does not match its logs.

# Cross-Embodiment VLA with a Latent World Model

One Vision-Language-Action (VLA) policy for two simulated robots with different action spaces, a 7-D Franka Panda arm (LIBERO) and a 4-D Sawyer arm (Meta-World), trained with an auxiliary latent world-model objective.

> **Status: Stage 0 is done; Stages 1–4 code, configs, unit tests, and Colab notebooks are built, and Stage 1 (`fp16` precision check), Stage 2, Stage 3 (+ 100 scripted Meta-World episodes), and Stage 4 (tuning-regime T4 feasibility + LoRA resume + `10/25/50` action-horizon sweep) smoke checks are verified on Colab T4.** Full 10k/20k-step Stage 1–4 experiment sweeps (`RUN_FULL_*=True`) have not been run yet, so no method comparison results are claimed yet. Every number that appears here comes from a logged run.

## Why this project

Robot foundation models increasingly have to serve more than one robot body from a single set of weights, and to anticipate how the scene will change rather than only output the next action. This project studies both at student-compute scale, in simulation only:

1. **Cross-embodiment.** Can one policy control a 7-D arm and a 4-D arm as well as two single-robot specialists trained with the same compute? Which way of conditioning on the robot works best?
2. **Latent world modeling.** Does adding a "predict the future" objective, in the style of FLARE, improve closed-loop success?
3. **Data and fine-tuning choices.** How do the robot data-mix ratio, extra self-generated episodes and the fine-tuning regime (action expert only vs LoRA vs full) change the results?

## Approach

**Model.** SmolVLA from Hugging Face LeRobot: a SmolVLM2 vision-language backbone plus an action expert trained from scratch with flow matching. It predicts chunks of 50 future actions from camera images, the robot state and a language instruction.

**Two robots, one action layout.**

| | LIBERO (Franka Panda) | Meta-World (Sawyer) |
|---|---|---|
| Action | 7-D: end-effector Δxyz, Δrotation (3), gripper | 4-D: end-effector Δxyz, gripper |
| State | 8-D | 4-D |
| Cameras | 2 (agent view + wrist), 256×256 | 1 (corner view), 480×480 |
| Data | `lerobot/libero` (1,693 demos, 40 tasks) | `lerobot/metaworld_mt50` (50 tasks) |

Meta-World actions go into the matching slots of the 7-D layout (Δxyz to Δxyz, gripper to gripper), and the rotation slots are masked out of the loss for Meta-World samples. Each robot keeps its own normalization statistics, and the missing wrist camera is given as an empty camera input.

Conditioning strategies to compare:

- naive zero-padding (no alignment, no robot signal)
- aligned + masked padding
- aligned + masked padding + a robot tag in the instruction (`robot: franka` / `robot: sawyer`)
- stretch goal: aligned padding + separate per-robot action input/output layers

**Latent world-model objective.** A small head reads the action expert's features and predicts the frozen vision encoder's embedding of the camera frame at the end of the executed action chunk (time t + H). Training loss = flow-matching action loss + λ · (1 − cosine similarity). The idea follows FLARE (Zheng et al., CoRL 2025), which aligns policy features with embeddings of future observations.

**Action selection.** At evaluation time, sweep how many of the predicted actions are executed before re-planning (10 / 25 / 50).

## Experiment plan

| Stage | Question | Compared runs |
|---|---|---|
| 1. Baselines | How well do single-robot SmolVLA policies do on this budget? | LIBERO-only vs Meta-World-only specialists |
| 2. World model | Does the latent world-model loss help? | λ = 0 / 0.1 / 0.5, prediction horizon H |
| 3. Two robots | Can one model match two specialists? | conditioning strategies, data-mix ratios, with and without self-generated Meta-World episodes |
| 4. Extras | Fine-tuning regime and action selection | expert only vs LoRA vs full; 10 / 25 / 50 executed actions |

Budgets, implementation notes and definitions of done are in [PLAN.md](PLAN.md).

## Evaluation protocol

- The main metric is closed-loop success rate in simulation, not offline loss.
- Task lists are fixed before training: LIBERO-Object (10 tasks) and 10 Meta-World tasks from the easy split.
- 10 episodes per task for exploratory runs and 50 per task for headline numbers, with fixed evaluation seeds.
- Headline comparisons use 3 training seeds and report mean ± std. Compared runs share the same steps, batch size and evaluation episodes.
- Published LIBERO-Object reference points from the OpenVLA paper: Diffusion Policy 92.5%, OpenVLA 88.4%. These used far more compute than this project and are context, not targets.

## Reproducibility

- Every run stores its resolved config, training seed, git commit and dataset revision next to its checkpoint.
- Runs write their metrics and summaries to log files next to the checkpoint, and results tables are generated from those logs by `scripts/make_tables.py`, never typed by hand. GitHub Actions rebuilds every table on each push and fails if one does not match its logs.
- LeRobot is pinned to one version. SmolVLA is extended by subclassing, not by editing the installed package.
- One script reproduces each table.

## Compute

Simulation only, no physical hardware. All training and evaluation run on a free Linux GPU notebook (Google Colab, one T4; Kaggle works too) through the notebooks in `notebooks/`, with headless rendering (`MUJOCO_GL=egl`). The Mac is used only to edit code, so no datasets or checkpoints are stored on it. Unit tests run on GitHub Actions. See [docs/notebooks.md](docs/notebooks.md).

## Repository layout

```
notebooks/                    Colab / Kaggle notebooks, one per stage
docs/                         how to run the notebooks; the ideas explained in simple words
src/xvla/
  data/mixed_embodiment.py    two-robot dataset, action alignment and masks, weighted sampling
  models/world_model_head.py  latent future-prediction head and loss
  models/embodiment.py        robot conditioning strategies
  eval/rollout.py             closed-loop evaluation for LIBERO and Meta-World
configs/                      one config per experiment, fixed task lists
scripts/                      training, evaluation, tables, scripted Meta-World episodes
results/                      tables and plots generated from logged runs
tests/                        CPU-only unit tests
```

## Results

### Stage 0: pipeline check (not a result)

[results/stage0.md](results/stage0.md) is generated by `scripts/make_tables.py` from the Stage 0 logs in [results/logs/stage0/](results/logs/stage0/). It lists both datasets as read at their pinned revisions, the headless simulator checks, one short SmolVLA training run per robot on a few demonstrations, and one closed-loop episode per simulator. These runs show that every piece of the pipeline works; their success rates say nothing about the method.

What the smoke test caught: the first Meta-World evaluation stopped before its first step. LeRobot feeds every observation in a dataset to the policy, so the checkpoint expected the Meta-World dataset's simulator object state (`observation.environment_state`), which the simulator does not return and a real robot could not measure. The Meta-World config now lists the policy's inputs (camera and robot state), a unit test guards this, and the run in the table is the rerun after the fix. See [docs/concepts.md](docs/concepts.md#what-the-policy-is-allowed-to-see).

### Stage 1: precision speed check (not a result)

[results/stage1.md](results/stage1.md) is generated from [results/logs/stage1/](results/logs/stage1/). On a Colab T4 (`configs/stage1/speed_libero_default.yaml`, 60 steps on LIBERO-Object: `454` episodes, `66,984` frames), LeRobot's default precision finished in `199.4` s (`2.075` s/step mean update, `2.57` GB peak VRAM, loss `2.043 → 1.497`, exit code `0`). The paired `configs/stage1/speed_libero_fp16.yaml` (`--accelerator.mixed_precision=fp16`) exited with code `1` because SmolVLA uses `BFloat16` and PyTorch's `GradScaler` raises `NotImplementedError` for `BFloat16` gradient unscaling (`_amp_foreach_non_finite_check_and_unscale_cuda`), so all later runs keep LeRobot's default precision. Full 10k-step specialist baselines (`configs/stage1/`) remain to be run via [notebooks/stage1_baselines.ipynb](notebooks/stage1_baselines.ipynb).

### Stage 2: latent world-model pipeline check (not a result)

[results/stage2.md](results/stage2.md) is generated from [results/logs/stage2/](results/logs/stage2/). On a Colab T4 (`stage2_wm_smoke_libero`, 200 steps, λ = 0.1, H = 50, MLP head), training ran in `663.0` s (`3.62` GB peak VRAM; loss `2.368 → 1.257`, world-model cosine loss `0.887 → 0.014`) and closed-loop LIBERO evaluation ran cleanly (`0/1`). Full 10k-step ablations (`configs/stage2/`) remain to be run via [notebooks/stage2_world_model.ipynb](notebooks/stage2_world_model.ipynb).

### Stage 3: cross-embodiment pipeline check & scripted data (not a result)

[results/stage3.md](results/stage3.md) is generated from [results/logs/stage3/](results/logs/stage3/). On a Colab T4:
- `scripts/generate_metaworld_episodes.py` generated `100/100` successful scripted Meta-World episodes (`6,437` frames across the 10 fixed tasks in `100` attempts, `521.17` s).
- `stage3_ce_smoke` (`aligned_masked_tag`, `1:1` Franka:Sawyer, 200 steps with world-model loss) trained in `675.3` s (`3.7` GB peak VRAM; loss `2.043 → 1.077`) and evaluated closed-loop in both LIBERO (`0/1`) and Meta-World (`0/1`, `avg_sum_reward` `184.26`).

Full 20k-step strategy, data-ratio, and scripted-mix runs (`configs/stage3/`) remain to be run via [notebooks/stage3_cross_embodiment.ipynb](notebooks/stage3_cross_embodiment.ipynb).

### Stage 4: fine-tuning regimes, T4 feasibility & action-horizon sweep (smoke check, not a result)

[results/stage4.md](results/stage4.md) is generated from [results/logs/stage4/](results/logs/stage4/). On a Colab T4 (`14.56` GiB VRAM, `batch_size=8` on LIBERO-Object):
- `expert_only` (`stage4_ft_smoke_expert`, `99.88M / 450.05M` trainable): `2.018` s/step mean update, `2.67` GB peak VRAM (`exit_code: 0`).
- `vlm_lora` (`stage4_ft_smoke_lora`, `r=16` on SmolVLM2 text layers, `101.42M / 451.58M` trainable): `2.327` s/step mean update, `2.88` GB peak VRAM, verified stop-at-step 20 and `--resume` to step 40 (`exit_code: 0`, loss `2.318 → 1.809`).
- `full` (`stage4_ft_smoke_full`, `392.90M / 450.05M` trainable): `exit_code: 1` (`torch.OutOfMemoryError` on `14.56` GiB T4 at `batch_size=8`).
- Action-selection evaluation sweep on `stage4_ft_smoke_lora` (`0/1` over 1 episode per setting): `n_action_steps=10` ran at `66.7` ms/step (`14.99` Hz policy rate, `4.15` Hz closed-loop); `n_action_steps=25` at `33.1` ms/step (`30.20` Hz policy rate, `10.91` Hz closed-loop); `n_action_steps=50` at `22.0` ms/step (`45.42` Hz policy rate, `12.53` Hz closed-loop).

Full 10k-step Stage 4 comparisons remain to be run via [notebooks/stage4_extras.ipynb](notebooks/stage4_extras.ipynb).

## References

- Shukor et al. *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.* 2025.
- Zheng et al. *FLARE: Robot Learning with Implicit World Modeling.* CoRL 2025.
- Kim et al. *OpenVLA: An Open-Source Vision-Language-Action Model.* CoRL 2024.
- Liu et al. *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning.* NeurIPS 2023 Datasets and Benchmarks.
- Yu et al. *Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning.* CoRL 2019.
- Hugging Face LeRobot: https://github.com/huggingface/lerobot

## Author

Sachin Chauhan, M.Tech CSE, NIT Warangal.

## License

MIT. See [LICENSE](LICENSE).

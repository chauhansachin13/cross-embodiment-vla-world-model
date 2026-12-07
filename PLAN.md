# Build plan

Simulation only. The goal is to finish Stages 0 to 3; Stage 4 is done if time allows. Rules for every stage are in [CLAUDE.md](CLAUDE.md).

## Facts checked before planning (LeRobot 0.7.1, main branch, December 2026)

- **LIBERO data.** `lerobot/libero` has 1,693 episodes, 273,465 frames and 40 tasks, with two 256×256 cameras, an 8-D state and a 7-D action (6-D end-effector delta + gripper). LIBERO installs only on Linux; set `MUJOCO_GL=egl` on headless machines. Pin `--dataset.revision` when reporting results.
- **Meta-World data.** `lerobot/metaworld_mt50` covers 50 tasks, with a 4-D action (3-D end-effector delta + gripper), a 4-D state and one 480×480 camera (`corner2`). Difficulty splits: easy (28 tasks), medium (11), hard (6), very hard (5). LeRobot pins `metaworld==3.0.0`.
- **SmolVLA.** It pads state and actions to 32 dims, but its loss keeps only the first `action_feature` dims, so a stock policy supports one action size. Defaults: `freeze_vision_encoder=True`, `train_expert_only=True`, `chunk_size=50`, `n_action_steps=50`. `empty_cameras` adds blank camera inputs.
- **Mixing datasets.** Multi-dataset training is switched off in LeRobot's dataset factory (`MultiLeRobotDataset` raises `NotImplementedError`), so the two-robot loader is written in this repo.
- **LoRA.** LeRobot has a built-in PEFT config (`PeftConfig`, `use_peft`).
- **Extra episodes.** Meta-World ships scripted expert policies (`metaworld.policies`), used here to generate additional "internal" episodes.
- **Python.** LeRobot 0.7.x requires Python 3.12 or newer.

## Stage 0: Setup (half a day to a day)

- Install LeRobot pinned to one commit with the `smolvla`, `metaworld` and `libero` extras in a Python 3.12 environment on the notebook GPU (`scripts/setup_env.sh`).
- Download both datasets and print their feature shapes.
- Write CPU-only unit tests for the action and state mapping on a handful of real samples.
- Smoke test: 200 training steps of SmolVLA on each dataset, then one evaluation episode per simulator, all on a Colab T4 (`notebooks/stage0_smoke_test.ipynb`).
- **Done when** both smoke tests run end to end in the notebook and their logs produce `results/stage0.md`.

## Stage 1: Baselines (2 to 3 days)

- Fix the task lists in `configs/tasks/`: all 10 LIBERO-Object tasks, and 10 Meta-World tasks from the easy split chosen now, before any training.
- Train two specialists with `--policy.type=smolvla --policy.load_vlm_weights=true`, using the same steps (start with 10k to 20k), batch size and learning-rate schedule. Set `scheduler_decay_steps` close to the number of steps.
- Evaluate with 10 episodes per task, then 50 per task for the final checkpoint. Use 3 seeds if the budget allows.
- Compare with published LIBERO-Object numbers (Diffusion Policy 92.5%, OpenVLA 88.4%, from the OpenVLA paper) and with the SmolVLA paper. Document the gap and its likely causes (steps, batch size, image resolution).
- **Done when** the specialist success rates are in `results/stage1.md`, generated from the logs.

## Stage 2: Latent world-model loss (3 to 4 days)

- `src/xvla/models/world_model_head.py`:
  - target `z`: frozen SmolVLM2 vision-encoder embedding (pooled) of the main camera frame at t + H, loaded through `delta_timestamps`
  - prediction `ẑ`: MLP over the action expert's pooled hidden states, or a learned future-query token
  - loss: `1 − cos(ẑ, stop_grad(z))`
- Total loss = flow-matching loss + λ · world-model loss.
- Ablations on LIBERO-Object: λ ∈ {0, 0.1, 0.5} and H ∈ {10, 50}, one seed each; then the best λ against λ = 0 over 3 seeds.
- Record the extra training cost of the world-model head.
- **Done when** `results/stage2.md` shows mean ± std over seeds and the cost overhead.

## Stage 3: One model, two robots (4 to 5 days)

- `src/xvla/data/mixed_embodiment.py` wraps both datasets and maps each sample to one schema:
  - action in the 7-D layout plus a per-dimension mask (Meta-World: Δxyz to slots 0–2, gripper to slot 6, rotation slots masked)
  - state padded, with a mask
  - camera slots `image` and `wrist_image` (blank wrist image for Meta-World)
  - the language instruction and a `robot_id`
  - per-robot normalization statistics
  - a `WeightedRandomSampler` with per-robot weights
- Check the gripper sign and scale conventions of both robots before training.
- Apply the per-sample action mask inside SmolVLA's loss by subclassing the policy, not by editing the package.
- Conditioning strategies: naive zero-padding; aligned + masked; aligned + masked + robot tag in the instruction; stretch goal: per-robot input/output layers.
- Data composition:
  - LIBERO:Meta-World sampling ratios 1:1, 3:1 and 1:3 at a fixed total number of steps
  - then 100 scripted Meta-World episodes (`scripts/generate_metaworld_episodes.py`, saved in LeRobot format) mixed in at weights 0, 0.5 and 1
- Evaluate the unified model on both task lists against the Stage 1 specialists at equal total compute (unified steps = the two specialists' steps added together).
- **Done when** `results/stage3.md` has the comparison table with seeds.

## Stage 4: Extras (if time allows)

- Fine-tuning regime: action expert only (default) vs LoRA on the VLM (`use_peft`) vs full fine-tuning (`train_expert_only=false`, `freeze_vision_encoder=false`), memory permitting.
- Action selection: execute 10, 25 or 50 of the 50 predicted actions before re-planning. This is evaluation-only, so no retraining is needed.
- Feasibility notes: training throughput, peak memory and control rate on the T4.

## Compute plan

- **Mac:** editing code and committing only. No Python runs or datasets on the Mac, to keep its disk free.
- **GitHub Actions:** the CPU-only unit tests and the check that every results table matches its logs, on every push.
- **Google Colab (Linux, one T4 16 GB):** all training and evaluation, through the notebooks in `notebooks/` (see [docs/notebooks.md](docs/notebooks.md)). A free session can end early and its disk is wiped, so from Stage 1 long runs copy their checkpoints out of the session (Google Drive or the Hugging Face Hub) and `scripts/train.py --resume` continues them in a new session.
- **Kaggle (Linux, 2× T4 16 GB, about 30 GPU-hours a week, up to 12 hours per session):** the same notebooks run there unchanged, as a second source of GPU time.
- **If compute runs short:** use fewer steps, keep 10 Meta-World tasks and one LIBERO suite, and ask for department GPU time. Shrinking the setup is fine; unequal comparisons are not.

## First-pass run budget

| Stage | Runs |
|---|---|
| 1 | 2 specialists × 1 seed, plus 2 more seeds later |
| 2 | 3 values of λ × 1 seed, then best λ vs λ = 0 × 3 seeds |
| 3 | 3–4 strategies × 1 seed, 3 ratios × 1 seed, best setup × 3 seeds |
| 4 | 3 regimes × 1 seed, plus an evaluation-only sweep |

# Cross-Embodiment VLA with a Latent World Model

One Vision-Language-Action (VLA) policy for two simulated robots with different action spaces, a 7-D Franka Panda arm (LIBERO) and a 4-D Sawyer arm (Meta-World), trained with an auxiliary latent world-model objective.

> **Status: work in progress.** The design and experiment plan below are fixed. Code and results are being added stage by stage, and no results are reported yet. Every number that appears here later will come from a logged run.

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
- Runs are logged (Weights & Biases or Trackio), and results tables are generated from the logs by a script, never typed by hand.
- LeRobot is pinned to one version. SmolVLA is extended by subclassing, not by editing the installed package.
- One script reproduces each table.

## Compute

Simulation only, no physical hardware. Development, unit tests and Meta-World runs happen on an Apple Silicon Mac (PyTorch MPS). LIBERO is Linux-only in LeRobot, so it runs on a Linux GPU, for example a Kaggle notebook with `MUJOCO_GL=egl`.

## Repository layout (planned)

```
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

None yet. Tables will be added here as each stage finishes.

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

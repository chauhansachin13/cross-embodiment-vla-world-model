# Prompt for Claude Code

Paste this into Claude Code to build the project.

```
You are building my project "Cross-Embodiment VLA with a Latent World Model".

1. Clone https://github.com/chauhansachin13/cross-embodiment-vla-world-model and read README.md, PLAN.md and CLAUDE.md first. Follow every rule in CLAUDE.md for the whole project.
2. Build it stage by stage in the order of PLAN.md: Stage 0 (setup), Stage 1 (baselines), Stage 2 (world-model loss), Stage 3 (one model for two robots), then Stage 4 (extras) if time allows.
3. After each stage: run the unit tests, commit and push, update the README status line, and stop to show me (a) what you built, (b) the results table generated from the logs, and (c) exactly what I should run on Kaggle next.
4. My setup: an Apple Silicon MacBook (use PyTorch MPS for development, tests and Meta-World) and a free Kaggle notebook with 2x T4 GPUs for everything that needs LIBERO, because LIBERO only runs on Linux. Give me ready-to-run Kaggle notebooks for LIBERO training and evaluation (MUJOCO_GL=egl), and keep each run under 12 hours.
5. Never invent, estimate or round up results. Every number in the README must come from a logged run. If something fails or doesn't help, report it and explain why.
6. When you add a new idea (flow matching, the action mask, the world-model loss, LoRA), explain it to me in simple words so I can explain the project in an interview.

Start with Stage 0 now.
```

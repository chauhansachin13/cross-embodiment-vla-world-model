# The ideas in this project, in simple words

Short explanations of each idea the project adds, written so they can be explained in an
interview. Each section names the file where the idea lives. Numbers about the data come from the
logged dataset report (`results/stage0.md`), never from this page.

## SmolVLA: the model being trained

A vision-language-action (VLA) model looks at camera images, reads the robot's state (where its hand
is, how open its gripper is) and a sentence such as "put the bowl on the plate", and outputs what
the robot should do next.

SmolVLA has two parts:

- **The VLM** (SmolVLM2, about 500 million parameters) is a pretrained vision-language model. It
  turns the images, the sentence and the state into features. By default it stays frozen, so its
  knowledge from web-scale pretraining is kept and training is cheap.
- **The action expert** is a smaller transformer trained from scratch. It reads the VLM's features
  and produces a *chunk* of 50 future actions at once, not one action at a time. Predicting a chunk
  makes motion smoother and means the large model runs less often.

Only the action expert is trained by default (`train_expert_only=True`), which is why the model fits
on one free 16 GB T4 GPU.

## Flow matching: how the action expert learns to output actions

Plain regression ("predict the action, penalise the squared error") has a problem: when a task can
be done in two valid ways (go left of the cup or right of it), regression learns the average, which
can be a bad path straight through the cup. Flow matching avoids this by learning to *generate*
an action chunk, the way image generators create pictures.

- **The picture.** Think of a cloud of random noise and a cloud of real action chunks. Flow matching
  learns a velocity field: at any point between the two clouds it says "move this way" to turn
  noise into a realistic action chunk.
- **Training (one step).** Take a real action chunk `A` from a demonstration and a random noise
  chunk `ε` of the same shape. Pick a time `t` between 0 and 1 and mix them:
  `x_t = t·ε + (1 − t)·A`. The network sees `x_t`, `t`, the images and the instruction, and must
  predict the direction `ε − A`. The loss is the mean squared error between its prediction and
  that true direction.
- **Using the model.** Start from pure noise (`t = 1`) and take 10 small steps, each moving along
  the predicted direction, until `t = 0`. What is left is the action chunk.
- **Why it is used here.** It keeps several valid ways of doing a task instead of averaging them,
  and 10 steps are fast enough for closed-loop control.

These are the conventions of the pinned LeRobot code (`FlowConvention.NOISE_AT_ONE`, 10 Euler
steps, `t` drawn from a Beta distribution that favours noisier mixes).

## One action layout for two robots, and the action mask

File: `src/xvla/data/mixed_embodiment.py` (tested in `tests/test_mapping.py`).

The two robots do not speak the same "action language":

| | Franka Panda (LIBERO) | Sawyer (Meta-World) |
|---|---|---|
| Action | 7 numbers: move x, y, z; rotate about x, y, z; gripper | 4 numbers: move x, y, z; gripper |
| State | 8 numbers: hand position (3), hand rotation (3), two finger joints | 4 numbers: hand position (3), gripper opening |

One model needs one output shape, so every action is written into a shared 7-slot layout.

- **Aligned layout (this project's method).** The Sawyer's x, y, z go into slots 0 to 2 and its
  gripper goes into slot 6, the same slots the Franka uses for the same meaning. Slots 3 to 5
  (rotation) have no Sawyer value.
- **The mask.** Each sample carries a mask saying which slots are real for its robot: Franka
  `1 1 1 1 1 1 1`, Sawyer `1 1 1 0 0 0 1`. The training loss is multiplied by the mask, so the
  model is never graded on slots the robot does not have. Without the mask, the model would be
  trained to output "zero rotation" for the Sawyer, which is a fake target, not a fact about the
  robot.
- **Naive layout (the baseline it is compared with).** Just append zeros to the Sawyer's 4 numbers.
  Its gripper then lands in slot 3, which for the Franka means "rotate about x". One output slot
  now means two different things depending on the robot, and the model has to untangle that on its
  own. A unit test checks this collision exactly.

The state goes through the same treatment with an 8-slot layout and its own mask.

The two grippers also use different number conventions (open and close signs and scales). The
dataset report lists the gripper values actually found in each dataset, so the mapping is checked
against the real data rather than assumed.

## What the policy is allowed to see

The Meta-World dataset stores three kinds of observation: the camera image, the robot's own state
(4 numbers), and `observation.environment_state`, 39 numbers read straight from the simulator, such
as exact object positions. A real robot cannot measure those 39 numbers, and LeRobot's Meta-World
simulator does not return them during evaluation.

By default LeRobot feeds every observation in the dataset to the policy. The first Stage 0
Meta-World checkpoint therefore expected the 39 numbers, and its evaluation stopped before the first
step with `Checkpoint feature missing from the simulator`. The configs now list the policy's inputs
(`policy.input_features`: camera and robot state), and a unit test checks that every Meta-World config
leaves the simulator state out. This also keeps the two robots on equal terms: the LIBERO dataset has
only cameras and robot state.

## Why Stage 0 is a smoke test

Stage 0 trains for only 200 steps on 5 episodes per robot and runs one evaluation episode in each
simulator. The goal is to prove that every piece runs end to end (installation, headless rendering,
data loading, training, checkpointing, closed-loop evaluation, log collection and the results
table) before spending GPU hours. A success rate near zero is expected and is not a result.

## How the numbers stay honest

- Every run writes `run_info.json` before it starts: the resolved config, the seed, the git commit,
  the exact LeRobot commit, the dataset revisions and the hardware.
- Tables in `results/` are generated by `scripts/make_tables.py` from those logs. GitHub Actions
  rebuilds them on every push and fails if a table differs from its logs, so a hand-edited number
  cannot slip in.

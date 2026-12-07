"""Two-robot dataset (PLAN.md, Stage 3). Not implemented yet.

Planned behaviour: map LIBERO (7-D Franka) and Meta-World (4-D Sawyer) samples
to one schema with
- actions in the 7-D layout plus a per-dimension loss mask
  (Meta-World: delta-xyz to slots 0-2, gripper to slot 6, rotation masked),
- a padded state with its mask,
- two camera slots (blank wrist camera for Meta-World),
- the language instruction and a robot id,
- per-robot normalization statistics,
and sample the two robots with configurable weights.
"""

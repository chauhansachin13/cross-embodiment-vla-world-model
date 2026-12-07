"""CPU-only tests for the action and state mapping between the two robots (Stage 0).

The real rows in tests/fixtures/real_samples.json were copied unchanged from the two datasets.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from xvla.data import mixed_embodiment as me

FIXTURE = Path(__file__).parent / "fixtures" / "real_samples.json"
PAIRS = [("libero", "franka"), ("metaworld", "sawyer")]


@pytest.fixture(scope="module")
def real() -> dict:
    return json.loads(FIXTURE.read_text())


def column(real: dict, benchmark: str, key: str) -> np.ndarray:
    return np.asarray([row[key] for row in real[benchmark]["rows"]], dtype=np.float32)


def test_fixture_matches_robot_specs(real):
    for benchmark, robot in PAIRS:
        spec = me.get_robot(robot)
        assert real[benchmark]["repo_id"] == spec.dataset_repo_id
        assert column(real, benchmark, "action").shape[1] == spec.action_dim
        assert column(real, benchmark, "observation.state").shape[1] == spec.state_dim
    assert (me.FRANKA.action_dim, me.FRANKA.state_dim) == (7, 8)
    assert (me.SAWYER.action_dim, me.SAWYER.state_dim) == (4, 4)


@pytest.mark.parametrize("layout", me.LAYOUTS)
@pytest.mark.parametrize(("benchmark", "robot"), PAIRS)
def test_action_round_trip_is_exact(real, benchmark, robot, layout):
    action = column(real, benchmark, "action")
    unified = me.action_to_unified(action, robot, layout)
    assert unified.shape == (len(action), me.UNIFIED_ACTION_DIM)
    assert unified.dtype == action.dtype
    np.testing.assert_array_equal(me.action_from_unified(unified, robot, layout), action)
    mask = me.action_mask(robot, layout)
    assert mask.sum() == action.shape[1]
    assert np.all(unified[:, ~mask] == 0)


@pytest.mark.parametrize("layout", me.LAYOUTS)
@pytest.mark.parametrize(("benchmark", "robot"), PAIRS)
def test_state_round_trip_is_exact(real, benchmark, robot, layout):
    state = column(real, benchmark, "observation.state")
    unified = me.state_to_unified(state, robot, layout)
    assert unified.shape == (len(state), me.UNIFIED_STATE_DIM)
    np.testing.assert_array_equal(me.state_from_unified(unified, robot, layout), state)
    mask = me.state_mask(robot, layout)
    assert mask.sum() == state.shape[1]
    assert np.all(unified[:, ~mask] == 0)


def test_masks():
    assert me.action_mask("franka", "aligned").tolist() == [True] * 7
    assert me.action_mask("franka", "naive").tolist() == [True] * 7
    assert me.action_mask("sawyer", "aligned").tolist() == [True, True, True, False, False, False, True]
    assert me.action_mask("sawyer", "naive").tolist() == [True, True, True, True, False, False, False]
    assert me.state_mask("franka", "aligned").tolist() == [True] * 8
    assert me.state_mask("sawyer", "aligned").tolist() == [True, True, True, False, False, False, True, False]
    assert me.state_mask("sawyer", "naive").tolist() == [True, True, True, True, False, False, False, False]


def test_aligned_layout_shares_meaningful_slots(real):
    libero = column(real, "libero", "action")
    metaworld = column(real, "metaworld", "action")
    unified_libero = me.action_to_unified(libero, "franka", "aligned")
    unified_metaworld = me.action_to_unified(metaworld, "sawyer", "aligned")
    np.testing.assert_array_equal(unified_libero[:, 6], libero[:, 6])
    np.testing.assert_array_equal(unified_metaworld[:, 6], metaworld[:, 3])
    np.testing.assert_array_equal(unified_metaworld[:, :3], metaworld[:, :3])
    assert me.slot_names("aligned")[6] == ["franka.gripper", "sawyer.gripper"]


def test_naive_layout_puts_sawyer_gripper_in_a_rotation_slot(real):
    metaworld = column(real, "metaworld", "action")
    unified = me.action_to_unified(metaworld, "sawyer", "naive")
    np.testing.assert_array_equal(unified[:, 3], metaworld[:, 3])
    assert me.slot_names("naive")[3] == ["franka.eef_drx", "sawyer.gripper"]
    assert me.slot_names("naive")[6] == ["franka.gripper"]


def test_real_gripper_values(real):
    # LIBERO: binary gripper command, -1 open and +1 close.
    libero_gripper = column(real, "libero", "action")[:, 6]
    assert set(np.unique(libero_gripper).tolist()) == {-1.0, 1.0}
    # Meta-World: continuous gripper effort inside [-1, 1]; the scripted demos here use 0.0 and 0.6.
    metaworld_gripper = column(real, "metaworld", "action")[:, 3]
    assert np.all((metaworld_gripper >= -1.0) & (metaworld_gripper <= 1.0))
    assert len(np.unique(metaworld_gripper)) > 1
    # Meta-World's gripper opening is 1.0 (fully open) at the first frame of an episode.
    first_frames = [row for row in real["metaworld"]["rows"] if row["frame_index"] == 0]
    assert first_frames and all(row["observation.state"][3] == 1.0 for row in first_frames)


def test_action_chunks_with_batch_dimensions():
    chunk = np.arange(2 * 50 * 4, dtype=np.float32).reshape(2, 50, 4)
    unified = me.action_to_unified(chunk, "sawyer")
    assert unified.shape == (2, 50, 7)
    np.testing.assert_array_equal(me.action_from_unified(unified, "sawyer"), chunk)
    single = me.action_to_unified(chunk[0, 0], "sawyer")
    assert single.shape == (7,)


def test_torch_tensors_are_supported():
    torch = pytest.importorskip("torch")
    chunk = torch.randn(3, 50, 4)
    unified = me.action_to_unified(chunk, "sawyer")
    assert isinstance(unified, torch.Tensor)
    assert unified.shape == (3, 50, 7) and unified.dtype == chunk.dtype
    assert torch.equal(me.action_from_unified(unified, "sawyer"), chunk)
    assert torch.all(unified[..., 3:6] == 0)


def test_wrong_inputs_raise():
    with pytest.raises(ValueError):
        me.action_to_unified(np.zeros((2, 7), dtype=np.float32), "sawyer")
    with pytest.raises(ValueError):
        me.action_from_unified(np.zeros((2, 4), dtype=np.float32), "sawyer")
    with pytest.raises(ValueError):
        me.state_to_unified(np.zeros((2, 4), dtype=np.float32), "franka")
    with pytest.raises(ValueError):
        me.action_to_unified(np.zeros(4, dtype=np.float32), "sawyer", layout="other")
    with pytest.raises(ValueError):
        me.get_robot("ur5")

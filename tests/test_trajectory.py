import numpy as np
import pytest

from ego2hand_rl.data.trajectory import load_trajectory


def test_trajectory_names_decouple_source_and_actuator_order(tmp_path):
    path = tmp_path / "motion.npz"
    pose = np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1))
    fingers = np.array([[1., 2.], [3., 4.]])
    np.savez(path, frames=[10, 11], time_s=[0., .02], wrist=pose, object=pose,
             fingers=fingers, finger_names=["flex", "abd"])
    motion = load_trajectory(path, "calibrated world")
    np.testing.assert_array_equal(motion.ordered("fingers", "finger_names", ("abd", "flex")), fingers[:, ::-1])
    with pytest.raises(ValueError, match="exactly"):
        motion.ordered("fingers", "finger_names", ("flex", "wrong"))

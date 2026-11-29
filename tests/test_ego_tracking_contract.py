from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from supermimic_research.strict_json import write_json
from supermimic_research.tasks.ego_tracking.reference import (
    Layout, bind, load_reference, member_pin,
)
from supermimic_research.tasks.ego_tracking.replay import Controls, integrate


XML = """
<mujoco>
  <option timestep="0.001"/>
  <worldbody>
    <geom name="table" type="plane" size="1 1 .1"/>
    <body name="wrist" pos="0 0 .3">
      <freejoint name="wrist"/>
      <geom type="sphere" size=".01" mass=".1"/>
      <body name="finger" pos="0 0 -.025">
        <joint name="flex" range="-65 65" limited="true"/>
        <geom type="sphere" size=".01" mass=".01"/>
        <site name="tip"/>
      </body>
    </body>
    <body name="object" pos="0 0 .03">
      <freejoint name="item"/>
      <geom type="box" size=".03 .03 .03" mass=".15"/>
    </body>
  </worldbody>
  <actuator><position joint="flex" ctrlrange="-1 1"/></actuator>
</mujoco>
"""
LAYOUT = Layout("wrist", "item", "table", ("tip",), ("flex",))


def test_scene_rejects_object_actuation():
    xml = XML.replace("</actuator>", '<motor joint="item" gear="1 0 0 0 0 0"/></actuator>')
    with pytest.raises(ValueError, match="driven only by contact"):
        bind(mujoco.MjModel.from_xml_string(xml), LAYOUT)


def test_reference_can_move_and_checks_payload_bytes(tmp_path: Path):
    root = tmp_path / "original"
    root.mkdir()
    model = mujoco.MjModel.from_xml_string(XML)
    scene = root / "scene.mjb"
    mujoco.mj_saveModel(model, str(scene), None)
    binding = bind(model, LAYOUT)
    arrays = root / "reference.npz"
    np.savez_compressed(
        arrays, frames=np.array([10, 11, 12]), time_s=np.array([0.0, 0.02, 0.04]),
        wrist=np.tile(model.qpos0[binding.wrist_pos], (3, 1)),
        object=np.tile(model.qpos0[binding.object_pos], (3, 1)),
        fingers=np.zeros((3, 1)), tips=np.zeros((3, 1, 3)),
        initial_qpos=model.qpos0, initial_qvel=np.zeros(model.nv), initial_ctrl=np.zeros(model.nu),
    )
    write_json(
        root / "reference.json",
        dict(
            schema="ego2hand.reference.v1", layout=vars(LAYOUT),
            wrist_servo=dict(pos_gain=32, rot_gain=35, lin_damping=65, ang_damping=1.1,
                             vmax=1.8, wmax=8, max_force=55, max_torque=4),
            files={scene.name: member_pin(scene), arrays.name: member_pin(arrays)},
        ),
    )
    moved = root.rename(tmp_path / "relocated")
    ref = load_reference(moved)
    assert ref.substeps == 20
    assert ref.frames.tolist() == [10, 11, 12]
    with (moved / "reference.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="Artifact bytes changed"):
        load_reference(moved)


def test_replay_integrates_only_recorded_wrist_and_fingers():
    model = mujoco.MjModel.from_xml_string(XML)
    binding = bind(model, LAYOUT)
    end = np.array([0, 10, 20])
    command = Controls(
        np.tile(model.qpos0, (3, 1)), np.zeros((3, model.nv)), np.zeros(model.nu),
        end, np.zeros((20, model.nu)), np.tile([0, 0, 1.2, 0, 0, 0], (20, 1)),
    )
    args = dict(engine="native", device="cpu", nconmax=128, njmax=384)
    one = integrate(model, binding, command, **args)
    two = integrate(model, binding, command, **args)
    for key in one:
        np.testing.assert_array_equal(one[key], two[key])
    assert (one["contacts"][:, 0] == 0).all()
    assert (one["contacts"][:, 1] > 0).all()
    np.testing.assert_allclose(one["qpos"][:, binding.object_pos][:, :2], 0, atol=1e-10)
    assert np.ptp(one["qpos"][:, binding.wrist_pos][:, 2]) > 0

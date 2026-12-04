from importlib.metadata import version
import json

import numpy as np
import pytest

from ego2hand_rl.cli import main
from ego2hand_rl.data.reference import load_reference


def prepare(tmp_path, *, reversed_drives=False, dt=0.002, period=0.004):
    folder = tmp_path / f"inputs-{reversed_drives}-{dt}-{period}"
    folder.mkdir(exist_ok=True)
    xml = folder / "arm.xml"
    actuators = [(name, f'<position joint="{name}" kp="10"/>') for name in ("arm", "finger", "inactive")]
    drives = "".join(line for _, line in (reversed(actuators) if reversed_drives else actuators))
    xml.write_text(f"""
<mujoco>
  <option timestep="{dt}" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" size="1 1 .1"/>
    <body name="base" pos="0 0 .15">
      <joint name="arm" range="-90 90"/>
      <geom type="sphere" size=".015"/>
      <body name="hand" pos="0 0 .04">
        <joint name="finger" range="-90 90"/>
        <geom type="sphere" size=".01"/>
        <site name="tip"/>
      </body>
      <body name="other" pos=".12 0 .04">
        <joint name="inactive" range="-90 90"/>
        <geom type="sphere" size=".01"/>
      </body>
    </body>
    <body name="object" pos=".2 0 .025">
      <freejoint name="object_free"/>
      <geom type="box" size=".025 .025 .025" mass=".07"/>
    </body>
  </worldbody>
  <actuator>{drives}</actuator>
</mujoco>
""", encoding="utf-8")
    desc = folder / "layout.json"
    desc.write_text(json.dumps(dict(
        source_id="sample", object_id="cube", world_frame="fixture",
        layout=dict(joint_names=["arm", "finger"], hand_body="hand", object_joint="object_free",
                    table_geom="table", fingertip_sites=["tip"]),
    )), encoding="utf-8")
    trajectory = folder / "motion.npz"
    n = 6
    np.savez_compressed(
        trajectory, frames=np.arange(n), time_s=np.arange(n) * period,
        object=np.tile([0.2, 0, 0.025, 1, 0, 0, 0], (n, 1)),
        joint_names=np.asarray(["finger", "arm"]),
        joints=np.column_stack((np.linspace(0.0, 0.05, n), np.linspace(0.1, 0.15, n))),
    )
    ref = folder / "reference"
    assert main(["prepare", "--joint-space", "--trajectory", str(trajectory), "--scene", str(xml),
                 "--layout", str(desc), "--out", str(ref)]) == 0
    return ref


def test_joint_bundle_decouples_actuator_and_observation_order(tmp_path):
    one = load_reference(prepare(tmp_path))
    two = load_reference(prepare(tmp_path, reversed_drives=True, dt=0.001))
    assert one.actuator == (0, 1) and two.actuator == (2, 1)
    assert one.substeps == 2 and two.substeps == 4
    np.testing.assert_array_equal(one.joints, two.joints)
    np.testing.assert_array_equal(one.joints[0], [0.1, 0.0])


def test_arm_training_actor_transfers_and_replays_substep_targets(tmp_path):
    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "5.4.2":
        pytest.skip("Train PPO in the pinned RSL-RL 5 profile")
    from ego2hand_rl.tasks import get_task

    one = prepare(tmp_path)
    two = prepare(tmp_path, reversed_drives=True, dt=0.001)
    config = tmp_path / "experiment.toml"
    config.write_text(
        f'worlds = 2\nsteps_per_world = 4\niterations = 1\n[experiment]\ntask = "tracking.arm_hand_object"\n'
        f'reference = "{one.relative_to(tmp_path).as_posix()}"\n',
        encoding="utf-8",
    )
    run = tmp_path / "training"
    assert main(["train", "--config", str(config), "--device", "cpu", "--out", str(run)]) == 0
    task = get_task("tracking.arm_hand_object")
    ref = load_reference(two)
    with pytest.raises(ValueError, match="reference bank"):
        task.make_env([load_reference(one), ref], 1, "cpu", task.config_type(), seed=0, training=False)
    actor = run / "policy"
    output = tmp_path / "transfer"
    assert main(["infer", "--policy", str(actor), "--reference", str(two), "--device", "cpu",
                 "--out", str(output)]) == 0
    with np.load(output / "joints.npz") as joints, np.load(output / "controls.npz") as commands:
        assert joints["names"].tolist() == ["arm", "finger"]
        assert joints["target_period_s"] == 0.001
        np.testing.assert_array_equal(joints["target_rad"], commands["ctrl"][:, list(ref.actuator)])
        assert commands["wrist"].shape == (len(commands["ctrl"]), 0)
        assert not commands["ctrl"][:, 0].any()
    replay = tmp_path / "replay"
    assert main(["replay", str(output), "--reference", str(two), "--device", "cpu", "--out", str(replay)]) == 0
    assert json.loads((replay / "replay.json").read_bytes())["metrics"]["max_qpos_delta"] == 0
    mismatch = prepare(tmp_path, period=0.006)
    with pytest.raises(ValueError, match="control period"):
        main(["infer", "--policy", str(actor), "--reference", str(mismatch), "--device", "cpu",
              "--out", str(tmp_path / "wrong_clock")])

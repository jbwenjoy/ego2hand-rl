"""Create a tiny, asset-free input for checking the whole training workflow."""

import argparse
import json
from pathlib import Path

import numpy as np


SCENE = """<mujoco model="tracking_demo">
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" size="1 1 .1"/>
    <body name="hand" pos="0 0 .22">
      <freejoint name="wrist"/>
      <inertial pos="0 0 0" mass=".4" diaginertia=".001 .001 .001"/>
      <geom type="sphere" size=".02" mass=".10"/>
      <body name="finger" pos=".025 0 0">
        <joint name="flex" axis="0 1 0" range="-50 50" armature=".002" damping=".12"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.05" size=".009" mass=".02"/>
        <site name="tip" pos="0 0 -.05"/>
      </body>
    </body>
    <body name="block" pos="0 0 .03">
      <freejoint name="item"/>
      <geom type="box" size=".025 .025 .03" mass=".15"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="flex" kp="12" ctrlrange="-.8 .8"/>
  </actuator>
</mujoco>
"""


def make_demo(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    frames = np.arange(16)
    time_s = frames * .020
    wrist = np.tile([0., 0., .22, 1., 0., 0., 0.], (len(frames), 1))
    wrist[:, 1] = .02 * np.sin(np.pi * time_s / time_s[-1])
    objects = np.tile([0., 0., .03, 1., 0., 0., 0.], (len(frames), 1))
    np.savez_compressed(output / "trajectory.npz", frames=frames, time_s=time_s, wrist=wrist,
                        object=objects, fingers=(.13 * np.sin(2 * np.pi * time_s))[:, None])
    (output / "scene.xml").write_text(SCENE, encoding="utf-8")
    (output / "layout.json").write_text(json.dumps({
        "source_id": "synthetic-tracking-demo", "object_id": "block", "world_frame": "MuJoCo world",
        "layout": dict(wrist_joint="wrist", object_joint="item", table_geom="table",
                       fingertip_sites=["tip"], finger_joints=["flex"]),
        "wrist_servo": dict(pos_gain=12, rot_gain=15, lin_damping=20, ang_damping=.08,
                            vmax=.5, wmax=4, max_force=12, max_torque=.25),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    make_demo(parser.parse_args().out)

"""Prepare a reference bundle from a model and a world-frame trajectory."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from ego2hand_rl.assets.scenes.mujoco import Layout, bind, load_scene
from ego2hand_rl.controllers.servo import WristServo
from ego2hand_rl.data.reference import Reference, write_reference
from ego2hand_rl.data.trajectory import load_trajectory
from ego2hand_rl.utils.artifacts import file_pin


def prepare_reference(scene: Path, trajectory: Path, descriptor: Path, output: Path) -> Reference:
    config = json.loads(descriptor.read_bytes())
    source = load_trajectory(trajectory, config["world_frame"])
    layout, servo = Layout(**config["layout"]), WristServo(**config["wrist_servo"])
    model = load_scene(scene)
    binding = bind(model, layout)
    motion = source.arrays
    count = len(motion["frames"])
    values = {name: motion[name] for name in ("frames", "time_s", "wrist", "object")}
    if "fingers" in motion:
        values["fingers"] = source.ordered("fingers", "finger_names", layout.finger_joints)
    elif "keypoints" in motion:
        from ego2hand_rl.data.wuji import retarget_fingers

        values["fingers"] = retarget_fingers(motion["keypoints"], layout.finger_joints, binding.finger_range)
    else:
        raise ValueError("Trajectory requires finger targets or Wuji hand keypoints")
    if values["fingers"].shape != (count, model.nu):
        raise ValueError("Finger targets must follow the model's actuator order")

    data = mujoco.MjData(model)
    initial = {"initial_qpos", "initial_qvel", "initial_ctrl"}
    if initial & motion.keys():
        if not initial <= motion.keys():
            raise ValueError("Specify all three initial state arrays together")
        values.update({name: motion[name] for name in initial})
    else:
        data.qpos[binding.wrist_pos] = values["wrist"][0]
        data.qpos[binding.object_pos] = values["object"][0]
        data.qpos[binding.finger_q] = values["fingers"][0]
        values.update(initial_qpos=data.qpos.copy(), initial_qvel=data.qvel.copy(),
                      initial_ctrl=values["fingers"][0].copy())
    if "tips" in motion:
        values["tips"] = source.ordered("tips", "tip_names", layout.fingertip_sites)
        tip_source = "world-frame trajectory"
    elif "keypoints" in motion and len(binding.tip_sites) == 5:
        values["tips"] = motion["keypoints"][:, [4, 8, 12, 16, 20]]
        tip_source = "measured hand keypoints"
    else:
        tips = []
        for i in range(count):
            data.qpos[binding.wrist_pos] = values["wrist"][i]
            data.qpos[binding.finger_q] = values["fingers"][i]
            mujoco.mj_kinematics(model, data)
            tips.append(data.site_xpos[binding.tip_sites].copy())
        values["tips"] = np.stack(tips)
        tip_source = "model forward kinematics"

    # Stable member order helps inspect or compare independently prepared bundles.
    values = {name: values[name] for name in (
        "frames", "time_s", "wrist", "fingers", "object", "tips", "initial_qpos", "initial_qvel", "initial_ctrl",
    )}
    return write_reference(
        scene, values, layout, servo, output,
        source_id=config["source_id"], object_id=config["object_id"], world_frame=source.world_frame,
        inputs={"scene": file_pin(scene), "trajectory": file_pin(trajectory), "descriptor": file_pin(descriptor),
                "tip_reference": tip_source},
    )

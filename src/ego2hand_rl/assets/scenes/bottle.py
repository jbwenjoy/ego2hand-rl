"""Assemble an external Wuji right hand and a procedural bottle in mjlab."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import tomllib

import mujoco
import numpy as np

from ego2hand_rl.assets.objects.bottle import BottleObject
from ego2hand_rl.assets.robots import wuji_hand2
from ego2hand_rl.utils.artifacts import member_pin

from .hand_object import _vector, mount_pose


@dataclass(frozen=True)
class BottleScene:
    robot_path: Path
    palm_position: tuple[float, ...]
    palm_orientation: tuple[float, ...]
    pregrasp: tuple[float, ...]
    cap_center: tuple[float, ...]
    bottle: BottleObject
    timestep: float
    substeps: int
    provenance: dict

    @property
    def control_dt(self):
        return self.timestep * self.substeps

    def assemble(self, spec):
        hand = mujoco.MjSpec.from_file(str(self.robot_path))
        wrist, mount = hand.body(wuji_hand2.PALM), hand.body(wuji_hand2.MOUNT)
        if wrist is None or mount is None or wrist.parent.name != mount.name:
            raise ValueError("Expected the standalone right Wuji Hand 2")
        mount.pos, mount.quat = mount_pose(self, wrist.pos, wrist.quat)
        if mount.joints:
            raise ValueError("The source hand must have a fixed mount")
        mount.add_freejoint(name="grasp_base")
        for sensor in list(hand.sensors):
            if sensor.name in ("r_wrist_imu_acc", "r_wrist_imu_gyro"):
                hand.delete(sensor)
        for keyframe in list(hand.keys):
            hand.delete(keyframe)
        # The scene owns physics options. Ignore the attached robot's standalone defaults.
        hand.option = mujoco.MjSpec().option
        spec.attach(hand, prefix="", frame=spec.worldbody.add_frame())
        spec.worldbody.add_body(name="grasp_target", mocap=True, pos=mount.pos, quat=mount.quat)
        spec.add_equality(
            name="grasp_drive", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="r_mount", name2="grasp_target", active=True, solref=[0.024, 1],
            data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.12],
        )
        self.bottle.attach(spec, self.cap_center)


def load_bottle_scene(recipe: Path, robot_model: Path | None = None, *, engine="warp") -> BottleScene:
    if engine != "warp":
        raise ValueError("The bottle scene currently uses mjlab Warp")
    recipe = recipe.resolve(strict=True)
    with recipe.open("rb") as stream:
        values = tomllib.load(stream)
    robot, obj, physics = (values[name] for name in ("robot", "object", "physics"))
    if robot["id"] != "wuji_hand2":
        raise ValueError("The bottle scene needs the standalone right Wuji Hand 2")
    path = robot_model or (recipe.parent / robot["mjcf"] if "mjcf" in robot else None)
    if path is None:
        raise ValueError("Set robot.mjcf in the scene recipe or pass --robot-model")
    path = path.resolve(strict=True)
    pin = member_pin(path)
    substeps, timestep = physics["substeps"], physics["timestep"]
    if type(substeps) is not int or substeps < 1 or not 0 < timestep < float("inf"):
        raise ValueError("Expected a positive physics timestep and control decimation")
    bottle = BottleObject(**{name: value for name, value in obj.items() if name != "cap_center"})
    provenance = dict(robot="wuji_hand2", controller="bottle_grasp", mjcf=pin, recipe=member_pin(recipe),
                      configuration=values, control_dt=timestep * substeps)
    if pin["sha256"] == wuji_hand2.MODEL_SHA256:
        provenance.update(source=wuji_hand2.SOURCE, revision=wuji_hand2.REVISION)
    scene = BottleScene(
        path, tuple(_vector(robot["palm_position"], 3, "robot.palm_position")),
        tuple(_vector(robot["palm_orientation"], 4, "robot.palm_orientation", unit=True)),
        tuple(_vector(robot.get("pregrasp", wuji_hand2.HOME), len(wuji_hand2.FINGER_JOINTS), "robot.pregrasp")),
        tuple(_vector(obj["cap_center"], 3, "object.cap_center")),
        bottle, timestep, substeps, provenance,
    )
    spec = mujoco.MjSpec()
    scene.assemble(spec)
    model = spec.compile()
    compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, compiled)
    provenance["assembly_sha256"] = hashlib.sha256(compiled).hexdigest()
    return scene

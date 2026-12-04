"""Assemble a fixed-base hand with a passive object for in-hand tasks."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import tomllib
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from ego2hand_rl.assets.robots import wuji_hand2
from ego2hand_rl.utils.artifacts import member_pin

if TYPE_CHECKING:
    import mujoco


@dataclass(frozen=True)
class Cube:
    half_size: tuple[float, ...]
    mass: float
    friction: tuple[float, ...]


@dataclass(frozen=True)
class StandaloneHand:
    path: Path
    palm_position: tuple[float, ...]
    palm_orientation: tuple[float, ...]
    cube: Cube


@dataclass(frozen=True)
class HandObjectScene:
    model: "mujoco.MjModel | None"
    hand: StandaloneHand | None
    palm: str
    object_body: str
    object_position: tuple[float, ...]
    object_orientation: tuple[float, ...]
    joints: tuple[str, ...]
    home: tuple[float, ...]
    substeps: int
    timestep: float
    provenance: dict

    @property
    def control_dt(self) -> float:
        return self.substeps * self.timestep


def _vector(values, size: int, name: str, *, unit: bool = False) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected {size} finite values for {name}")
    if unit and not np.isclose(np.linalg.norm(array), 1.0, atol=1e-6, rtol=0):
        raise ValueError(f"Expected a unit wxyz quaternion for {name}")
    return array


def mount_pose(hand: StandaloneHand, wrist_position, wrist_orientation):
    """Place the physical mount so the fixed wrist reaches the requested palm pose."""
    rot = Rotation.from_quat(hand.palm_orientation, scalar_first=True) * Rotation.from_quat(
        wrist_orientation, scalar_first=True,
    ).inv()
    return np.asarray(hand.palm_position) - rot.apply(wrist_position), rot.as_quat(scalar_first=True)


def _compile_mujoco(path, hand, object_body, position, orientation, timestep, integrator, palm):
    import mujoco

    spec = mujoco.MjSpec.from_file(str(path))
    if hand:
        wrist, mount = spec.body(palm), spec.body(wuji_hand2.MOUNT)
        if wrist is None or mount is None or wrist.parent.name != mount.name:
            raise ValueError("Expected the standalone Wuji wrist directly under its mount")
        mount.pos, mount.quat = mount_pose(hand, wrist.pos, wrist.quat)
        # The fixed wrist IMU does not contribute observations in this task.
        for sensor in list(spec.sensors):
            if sensor.name in ("r_wrist_imu_acc", "r_wrist_imu_gyro"):
                spec.delete(sensor)
        cube = spec.worldbody.add_body(name=object_body, pos=position, quat=orientation)
        cube.add_freejoint()
        cube.add_geom(
            name=f"{object_body}_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=hand.cube.half_size, mass=hand.cube.mass, friction=hand.cube.friction,
            condim=4, rgba=(0.25, 0.65, 0.85, 1.0),
        )
    spec.option.timestep = timestep
    if integrator:
        try:
            spec.option.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{integrator.upper()}")
        except AttributeError as error:
            raise ValueError(f"Unknown MuJoCo integrator {integrator!r}") from error
    model = spec.compile()
    compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, compiled)
    return model, hashlib.sha256(compiled).hexdigest()


def load_hand_object_scene(recipe: Path, robot_model: Path | None = None, *, engine: str = "warp") -> HandObjectScene:
    """Read a scene recipe and materialize the version required by its backend."""
    recipe = recipe.resolve(strict=True)
    with recipe.open("rb") as stream:
        values = tomllib.load(stream)
    robot = values["robot"]
    obj = values["object"]
    physics = values["physics"]
    robot_id = robot["id"]
    controller = robot.get("controller", "joint_position")
    if controller != "joint_position":
        raise ValueError(f"Unsupported controller for in-hand tasks: {controller!r}")
    palm = robot.get("palm", wuji_hand2.PALM)
    joints = tuple(robot.get("joints", wuji_hand2.FINGER_JOINTS))
    if not joints or len(set(joints)) != len(joints):
        raise ValueError("The scene needs distinct named hand joints")
    home = _vector(robot.get("home", wuji_hand2.HOME), len(joints), "robot.home")
    position = _vector(obj["position"], 3, "object.position")
    orientation = _vector(obj.get("orientation", [1, 0, 0, 0]), 4, "object.orientation", unit=True)
    object_body = obj["body"]
    substeps = physics["substeps"]
    timestep = physics["timestep"]
    if type(substeps) is not int or substeps < 1 or not 0 < timestep < float("inf"):
        raise ValueError("Expected a positive physics timestep and integer control decimation")

    hand = None
    if "mjcf" in values:
        if engine == "isaac":
            raise ValueError("Isaac evaluation currently uses the standalone Wuji Hand 2 recipe")
        if robot_model is not None:
            raise ValueError("A complete scene recipe already supplies its MJCF")
        path = (recipe.parent / values["mjcf"]).resolve(strict=True)
        provenance = {"mjcf": member_pin(path)}
    else:
        if robot_id != "wuji_hand2" or palm != wuji_hand2.PALM:
            raise ValueError("The built-in scene builder uses the standalone right Wuji Hand 2")
        model_path = robot_model or (recipe.parent / robot["mjcf"] if "mjcf" in robot else None)
        if model_path is None:
            raise ValueError("Set robot.mjcf in the scene recipe or pass --robot-model")
        path = model_path.resolve(strict=True)
        pin = member_pin(path)
        provenance = {"mjcf": pin}
        if pin["sha256"] == wuji_hand2.MODEL_SHA256:
            provenance.update(source=wuji_hand2.SOURCE, revision=wuji_hand2.REVISION)
        palm_position = _vector(robot["palm_position"], 3, "robot.palm_position")
        palm_quat = _vector(robot["palm_orientation"], 4, "robot.palm_orientation", unit=True)
        half_size = _vector(obj["half_size"], 3, "object.half_size")
        friction = _vector(obj["friction"], 3, "object.friction")
        mass = obj["mass"]
        if np.any(half_size <= 0) or np.any(friction < 0) or not 0 < mass < float("inf"):
            raise ValueError("Expected positive cube dimensions and mass and nonnegative friction")
        hand = StandaloneHand(path, tuple(palm_position), tuple(palm_quat), Cube(tuple(half_size), mass, tuple(friction)))

    model = None
    if engine != "isaac":
        integrator = physics.get("integrator", "implicitfast" if hand else None)
        model, digest = _compile_mujoco(path, hand, object_body, position, orientation, timestep, integrator, palm)
        provenance["compiled_sha256"] = digest
    provenance.update(
        robot=robot_id, controller=controller, recipe=member_pin(recipe), configuration=values,
        control_dt=substeps * timestep,
    )
    return HandObjectScene(model, hand, palm, object_body, tuple(position), tuple(orientation), joints, tuple(home),
                         substeps, timestep, provenance)

"""Portable bundle for already-retargeted, named joint trajectories."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import mujoco
import numpy as np

from ego2hand_rl.assets.scenes.joint_tracking import JointLayout, bind_joint_tracking
from ego2hand_rl.assets.scenes.mujoco import Binding, load_scene
from ego2hand_rl.data.reference import publish_reference
from ego2hand_rl.data.trajectory import load_trajectory, load_arrays
from ego2hand_rl.utils.artifacts import file_pin, verify_file_pin


SCHEMA = "ego2hand.joint-reference.v1"


@dataclass(frozen=True)
class JointReference:
    root: Path
    manifest: dict
    binding: Binding
    layout: JointLayout
    actuator: tuple[int, ...]
    frames: np.ndarray
    time_s: np.ndarray
    joints: np.ndarray
    object: np.ndarray
    initial_qpos: np.ndarray
    initial_qvel: np.ndarray
    initial_ctrl: np.ndarray
    substeps: int

    @property
    def model_path(self) -> Path:
        return self.root / "scene.mjb"

    @property
    def identity(self) -> str:
        return file_pin(self.root / "reference.json")["sha256"]

    @property
    def control_dt(self) -> float:
        return float(self.time_s[1] - self.time_s[0])

    @property
    def batch_signature(self):
        return self.manifest["files"]["scene.mjb"], self.layout, self.substeps


def _validate(model, layout, values):
    binding, actuator, limits = bind_joint_tracking(model, layout)
    frames = values["frames"]
    if frames.ndim != 1 or len(frames) < 2 or frames.dtype.kind not in "iu" or np.any(frames[1:] <= frames[:-1]):
        raise ValueError("Expected at least two increasing integer source frames")
    count = len(frames)
    shapes = dict(time_s=(count,), joints=(count, len(actuator)), object=(count, 7),
                  initial_qpos=(model.nq,), initial_qvel=(model.nv,), initial_ctrl=(model.nu,))
    if values.keys() != {"frames", *shapes}:
        raise ValueError("Unexpected joint reference arrays")
    for name, shape in shapes.items():
        array = values[name]
        if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
            raise ValueError(f"Expected finite float {name} with shape {shape}")
    times = values["time_s"]
    periods = np.diff(times)
    substeps = int(round(periods[0] / model.opt.timestep))
    if times[0] != 0 or substeps < 1 or not np.allclose(periods, substeps * model.opt.timestep, atol=1e-8, rtol=0):
        raise ValueError("Source clock must be uniform with an integer number of physics substeps")
    for quaternions in (values["object"][:, 3:], values["initial_qpos"][binding.object_pos][3:]):
        if not np.allclose(np.linalg.norm(quaternions, axis=-1), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Object poses require unit wxyz quaternions")
    named_limits = limits[list(actuator)]
    for label, value, bounds in (
        ("reference joint targets", values["joints"], named_limits),
        ("initial controls", values["initial_ctrl"], limits),
    ):
        if np.any(value < bounds[:, 0] - 1e-6) or np.any(value > bounds[:, 1] + 1e-6):
            raise ValueError(f"{label} exceed the compiled position limits")
    return binding, actuator, substeps


def load_joint_reference(root: Path, manifest: dict) -> JointReference:
    for name in ("scene.mjb", "reference.npz"):
        verify_file_pin({**manifest["files"][name], "path": root / name})
    values = load_arrays(root / "reference.npz")
    layout = JointLayout(**manifest["layout"])
    binding, actuator, substeps = _validate(load_scene(root / "scene.mjb"), layout, values)
    return JointReference(root, manifest, binding, layout, actuator, **values, substeps=substeps)


def prepare_joint_reference(scene: Path, trajectory: Path, descriptor: Path, output: Path) -> JointReference:
    config = json.loads(descriptor.read_bytes())
    source = load_trajectory(trajectory, config["world_frame"], joint_space=True)
    layout = JointLayout(**config["layout"])
    model = load_scene(scene)
    binding, actuator, _ = bind_joint_tracking(model, layout)
    disable_noslip = config.get("disable_noslip", False)
    if type(disable_noslip) is not bool:
        raise ValueError("disable_noslip must be a boolean")
    if disable_noslip:
        model.opt.noslip_iterations = 0
    timestep = config.get("physics_timestep_s")
    if timestep is not None:
        if isinstance(timestep, bool) or not 0 < timestep < float("inf"):
            raise ValueError("physics_timestep_s must be finite and positive")
        model.opt.timestep = timestep
    motion = source.arrays
    if "joint_names" not in motion:
        raise ValueError("Joint-space trajectories must supply explicit joint_names")
    values = {name: motion[name] for name in ("frames", "time_s", "object")}
    values["joints"] = source.ordered("joints", "joint_names", layout.joint_names)
    initial = ("initial_qpos", "initial_qvel", "initial_ctrl")
    if motion.keys() & set(initial):
        if not set(initial) <= motion.keys():
            raise ValueError("Specify all three initial state arrays together")
        values.update({name: motion[name] for name in initial})
    else:
        data = mujoco.MjData(model)
        data.qpos[binding.object_pos] = values["object"][0]
        data.qpos[binding.finger_q] = values["joints"][0]
        values.update(initial_qpos=data.qpos.copy(), initial_qvel=data.qvel.copy(),
                      initial_ctrl=data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]].copy())
    _validate(model, layout, values)
    metadata = dict(
        schema=SCHEMA, source_id=config["source_id"], object_id=config["object_id"],
        world_frame=source.world_frame, quaternion="wxyz", units="m, rad, s",
        clock="nominal source frame clock", layout=asdict(layout),
        inputs=dict(scene=file_pin(scene), trajectory=file_pin(trajectory), descriptor=file_pin(descriptor),
                    disable_noslip=disable_noslip, physics_timestep_s=timestep),
    )
    return publish_reference(model, scene, values, metadata, output, copy_compiled=not disable_noslip and timestep is None)

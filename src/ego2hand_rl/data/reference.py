"""Portable reference bundles for one floating hand and one passive object."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from ego2hand_rl.assets.scenes.mujoco import Binding, Layout, bind, load_scene
from ego2hand_rl.controllers.servo import WristServo
from ego2hand_rl.data.trajectory import load_arrays
from ego2hand_rl.utils.artifacts import file_pin, member_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json


@dataclass(frozen=True)
class Reference:
    root: Path
    manifest: dict
    binding: Binding
    servo: WristServo
    frames: np.ndarray
    time_s: np.ndarray
    wrist: np.ndarray
    fingers: np.ndarray
    object: np.ndarray
    tips: np.ndarray
    initial_qpos: np.ndarray
    initial_qvel: np.ndarray
    initial_ctrl: np.ndarray
    substeps: int

    @property
    def model_path(self) -> Path:
        return self.root / "scene.mjb"

    @property
    def control_dt(self) -> float:
        return float(self.time_s[1] - self.time_s[0])

    @property
    def batch_signature(self) -> tuple:
        return self.manifest["files"]["scene.mjb"], self.manifest["layout"], self.servo, self.substeps

    @property
    def identity(self) -> str:
        return file_pin(self.root / "reference.json")["sha256"]


def load_reference(root: Path):
    root = root.resolve(strict=True)
    manifest = json.loads((root / "reference.json").read_bytes())
    if manifest["schema"] == "ego2hand.joint-reference.v1":
        from ego2hand_rl.data.joint_reference import load_joint_reference

        return load_joint_reference(root, manifest)
    if manifest["schema"] != "ego2hand.reference.v1":
        raise ValueError("Unsupported reference schema")
    for name in ("scene.mjb", "reference.npz"):
        verify_file_pin({**manifest["files"][name], "path": root / name})
    layout = Layout(**manifest["layout"])
    model = load_scene(root / "scene.mjb")
    servo = WristServo(**manifest["wrist_servo"])
    values = load_arrays(root / "reference.npz")
    binding, substeps = _validate(model, layout, values)
    return Reference(root, manifest, binding, servo, **values, substeps=substeps)


def _validate(model, layout, values):
    binding = bind(model, layout)
    frames = values.get("frames")
    if frames is None or frames.ndim != 1 or frames.dtype.kind not in "ui" or len(frames) < 2:
        raise ValueError("Expected strictly increasing source frame IDs")
    if np.any(frames[1:] <= frames[:-1]):
        raise ValueError("Expected strictly increasing source frame IDs")
    count = len(frames)
    shapes = {
        "time_s": (count,), "wrist": (count, 7), "fingers": (count, model.nu),
        "object": (count, 7), "tips": (count, len(layout.fingertip_sites), 3),
        "initial_qpos": (model.nq,), "initial_qvel": (model.nv,), "initial_ctrl": (model.nu,),
    }
    for name, shape in shapes.items():
        value = values.get(name)
        if value is None or value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError(f"Invalid reference array: {name}, expected {shape} of finite floats")
    for name, quat in (
        ("wrist", values["wrist"][:, 3:]), ("object", values["object"][:, 3:]),
        ("initial wrist", values["initial_qpos"][binding.wrist_pos][3:]),
        ("initial object", values["initial_qpos"][binding.object_pos][3:]),
    ):
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=1e-6, rtol=0):
            raise ValueError(f"Invalid wxyz quaternion: {name}")
    periods = np.diff(values["time_s"])
    if not np.isfinite(periods).all() or np.any(periods <= 0) or model.opt.timestep <= 0:
        raise ValueError("Expected a positive source control period and physics timestep")
    substeps = int(round(periods[0] / model.opt.timestep))
    if (
        values["time_s"][0] != 0 or substeps < 1 or not np.allclose(
            periods, substeps * model.opt.timestep, atol=1e-8, rtol=0
        )
    ):
        raise ValueError("The source control period must be an integer number of physics substeps")
    unexpected = set(values) - {"frames", *shapes}
    if unexpected:
        raise ValueError(f"Unsupported reference members: {sorted(unexpected)}")
    return binding, substeps


def write_reference(
    scene: Path, values: dict[str, np.ndarray], layout: Layout, servo: WristServo, output: Path,
    *, source_id: str, object_id: str, world_frame: str, inputs: dict,
) -> Reference:
    """Validate and publish a complete reference without modifying the source files."""
    scene = scene.resolve(strict=True)
    model = load_scene(scene)
    _validate(model, layout, values)
    metadata = dict(
        schema="ego2hand.reference.v1", source_id=source_id, object_id=object_id,
        world_frame=world_frame, quaternion="wxyz", units="m, rad, s",
        clock="nominal source frame clock", layout=asdict(layout), wrist_servo=asdict(servo), inputs=inputs,
    )
    return publish_reference(model, scene, values, metadata, output)


def publish_reference(model, scene, values, metadata, output, *, copy_compiled=True):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reference-", dir=output.parent) as work:
        staged = Path(work) / "bundle"
        staged.mkdir()
        compiled = staged / "scene.mjb"
        if copy_compiled and scene.suffix.lower() == ".mjb":
            shutil.copyfile(scene, compiled)
        else:
            mujoco.mj_saveModel(model, str(compiled), None)
        np.savez_compressed(staged / "reference.npz", **values)
        write_json(staged / "reference.json", dict(
            **metadata, files={name: member_pin(staged / name) for name in ("scene.mjb", "reference.npz")},
        ))
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return load_reference(output)

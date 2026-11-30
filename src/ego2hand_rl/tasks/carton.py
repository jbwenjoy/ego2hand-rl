"""HO-Cap carton replay import and evaluation protocol."""

from __future__ import annotations

from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ego2hand_rl.assets.scenes.mujoco import Binding, Layout, bind, load_scene
from ego2hand_rl.data.controls import Controls, read_controls
from ego2hand_rl.data.reference import Reference, load_arrays
from ego2hand_rl.envs.replay import metrics, record_replay, rms
from ego2hand_rl.utils.artifacts import file_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json


def load_carton_replay(path: Path) -> tuple[mujoco.MjModel, Binding, Controls, np.ndarray]:
    """Read the original data-only carton archive without executing its bundled script."""
    with ZipFile(path) as archive:
        # A compiled model must be loaded from a file. The context unlinks this one file.
        with tempfile.NamedTemporaryFile(suffix=".mjb", delete_on_close=False) as model_file:
            model_file.write(archive.read("scene.mjb"))
            model_file.flush()
            model = mujoco.MjModel.from_binary_path(model_file.name)
        with np.load(io.BytesIO(archive.read("controls.npz")), allow_pickle=False) as stored:
            expected = stored["source_carton"]
            command = Controls(
                stored["expected_qpos"], stored["expected_qvel"], stored["initial_ctrl"],
                stored["frame_end_substep"], stored["finger_target"], stored["wrist_wrench"],
            )
            np.testing.assert_array_equal(command.qpos[0], stored["initial_qpos"])
            np.testing.assert_array_equal(command.qvel[0], stored["initial_qvel"])
    layout = Layout(
        "wrist_free", "carton_free", "table", tuple(f"right_finger{i}_tip" for i in range(1, 6)),
        tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0]),
    )
    source = np.column_stack((expected[:, :3, 3], Rotation.from_matrix(expected[:, :3, :3]).as_quat(scalar_first=True)))
    return model, bind(model, layout), command, source


def replay_archive(
    archive_path: Path, reference: Reference, output: Path, *, engine: str | None = None, device: str | None = None,
) -> dict:
    with ZipFile(archive_path) as archive:
        if sha256(archive.read("scene.mjb")).hexdigest() != reference.manifest["files"]["scene.mjb"]["sha256"]:
            raise ValueError("Archived controls and reference must use the same compiled scene")
    model, binding, command, source = load_carton_replay(archive_path)
    np.testing.assert_allclose(source, reference.object, atol=1e-9, rtol=0)
    return record_replay(
        model, binding, command, reference, output, input_pin=file_pin(archive_path), recorded_engine="native",
        engine=engine or "native", device=device or "cuda:0", nconmax=128, njmax=384,
    )


def score(model, reference: Reference, actual, result, cfg: dict, replay_tolerance: float | None) -> dict:
    """Apply the archived carton criteria, distinguishing live and independent evidence."""
    binding = reference.binding
    count = len(actual["qpos"])
    if count > len(reference.frames):
        raise ValueError("Rollout exceeded the source window")
    complete = count == len(reference.frames)
    source = reference.object
    up = -model.opt.gravity / np.linalg.norm(model.opt.gravity)
    source_lift = (source[:, :3] - source[0, :3]) @ up * 1000
    airborne = source_lift[1:] > cfg["source_lift_for_airborne_mm"]
    if not np.isclose(reference.control_dt * cfg["fps_nominal"], 1.0, atol=1e-7, rtol=0):
        raise ValueError("Reference clock differs from the frozen evaluation protocol")
    weight = model.body_mass[binding.object_body] * np.linalg.norm(model.opt.gravity)
    hand, table, contacts, penetration, self_overlap, excursion = actual["contacts"].T
    supported = (
        (table / weight < cfg["maximum_table_mean_force_in_air_bodyweights"])
        & (hand / weight >= cfg["minimum_hand_mean_force_in_air_bodyweights"])
    )
    supported_air = int((supported & airborne[:len(supported)]).sum())
    n_release = cfg["release_last_n_intervals"]
    static_pos = rms(np.linalg.norm(source[:, :3] - source[0, :3], axis=1) * 1000)
    reference_rot = Rotation.from_quat(source[:, 3:], scalar_first=True)
    static_rot = rms(np.rad2deg((reference_rot[0].inv() * reference_rot).magnitude()))
    result.update(
        complete_source_window=complete, source_airborne_intervals=int(airborne.sum()),
        supported_airborne_intervals=supported_air, peak_source_lift_mm=float(source_lift.max()),
        min_table_bodyweights_final=float(table[-n_release:].min() / weight),
        max_hand_contacts_final=int(contacts[-n_release:].max()),
        max_carton_penetration_mm=float(penetration.max() * 1000),
        max_self_penetration_mm=float(self_overlap.max() * 1000),
        max_joint_excursion_deg=float(np.rad2deg(excursion.max())),
        actual_fingertip_rms_mm=rms(np.linalg.norm(actual["tips"] - reference.tips[:count], axis=2) * 1000),
        stationary_position_rms_mm=static_pos, stationary_rotation_rms_deg=static_rot,
    )
    gates = {
        "complete_source_window": complete,
        "position": result["position_rms_mm"] <= cfg["maximum_position_rms_mm"]
                    and result["position_peak_mm"] <= cfg["maximum_position_error_mm"],
        "rotation": result["rotation_rms_deg"] <= cfg["maximum_rotation_rms_deg"]
                    and result["rotation_peak_deg"] <= cfg["maximum_rotation_error_deg"],
        "beats_fixed_pose": result["position_rms_mm"] < static_pos and result["rotation_rms_deg"] < static_rot,
        "endpoint": complete and result["endpoint_error_mm"] <= cfg["maximum_endpoint_error_mm"],
        "lift": abs(result["peak_lift_mm"] - source_lift.max()) <= cfg["maximum_peak_lift_error_mm"],
        "hand_support_in_air": airborne.any() and supported_air / airborne.sum() >= cfg["minimum_supported_airborne_fraction"],
        "release": complete and len(table) >= n_release and result["max_hand_contacts_final"] == 0
                   and result["min_table_bodyweights_final"] >= cfg["minimum_final_table_support_bodyweights"],
        "penetration": result["max_carton_penetration_mm"] <= cfg["maximum_carton_penetration_mm"]
                       and result["max_self_penetration_mm"] <= cfg["maximum_self_penetration_mm"],
        "joint_limits": result["max_joint_excursion_deg"] <= cfg["maximum_joint_excursion_deg"],
        "hand_tracking": result["actual_fingertip_rms_mm"] <= cfg["maximum_fingertip_rms_mm"],
        "recorded_command_replay": replay_tolerance is not None
                                   and max(result["max_qpos_delta"], result["max_qvel_delta"]) <= replay_tolerance,
    }
    return dict(
        metrics=result, gates=gates,
        passed_physical_gates=all(value for name, value in gates.items() if name != "recorded_command_replay"),
        passed_numeric_development_gates=all(gates.values()),
    )


def score_recording(input_dir: Path, ref: Reference, protocol: Path, output: Path, *, live: bool = False) -> dict:
    """Apply a pick-and-place protocol to verified live or independent evidence."""
    model = load_scene(ref.model_path)
    cfg = json.loads(protocol.read_bytes())
    receipt = input_dir / ("rollout.json" if live else "replay.json")
    report = json.loads(receipt.read_bytes())
    schema = "ego2hand.controls.v1" if live else "ego2hand.replay.v1"
    if report["schema"] != schema or report["reference"] != ref.identity:
        raise ValueError("Evidence uses a different schema or reference")
    if live:
        if "observed" not in report:
            raise ValueError("This rollout has no recorded contact evidence for live scoring")
        command = read_controls(verify_file_pin({**report["controls"], "path": input_dir / "controls.npz"}))
        command.validate(model)
        actual = load_arrays(verify_file_pin({**report["observed"], "path": input_dir / "observed.npz"}))
        actual.update(qpos=command.qpos, qvel=command.qvel)
        measurement = metrics(model, ref.binding, actual, ref.object, command)
        del measurement["max_qpos_delta"], measurement["max_qvel_delta"]
        result = score(model, ref, actual, measurement, cfg, None)
        result["rollout"] = file_pin(receipt)
    else:
        actual = load_arrays(verify_file_pin({**report["evidence"], "path": input_dir / "evidence.npz"}))
        tolerance = 1e-9 if report["engine"] == "native" else 1e-5
        result = score(model, ref, actual, report["metrics"], cfg, tolerance)
        result["replay"] = file_pin(receipt)
    result["protocol"] = file_pin(protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    write_json(output, result)
    return result

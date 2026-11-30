"""Import existing HO-Cap retarget receipts without an upstream runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ego2hand_rl.assets.scenes.mujoco import Layout, load_scene
from ego2hand_rl.data.reference import Reference, WristServo, load_arrays, write_reference
from ego2hand_rl.utils.artifacts import file_pin, verify_file_pin
from ego2hand_rl.utils.transforms import matrix_to_pose


def prepare_carton(report_path: Path, output: Path) -> Reference:
    """Import a retargeted HO-Cap trace with its original model and source receipt."""
    report = json.loads(report_path.read_bytes())
    model_path = verify_file_pin(report["mjb"])
    trace_path = verify_file_pin(report["trace"])
    source_report_path = verify_file_pin(report["source_report"])
    source = json.loads(source_report_path.read_bytes())
    source_path = verify_file_pin(source["source_poses"])
    raw = load_arrays(source_path)
    retarget = load_arrays(trace_path)
    np.testing.assert_array_equal(raw["frames"], retarget["source_frame_ids"] if "source_frame_ids" in retarget else retarget["frame_index"])
    np.testing.assert_array_equal(raw["world_from_carton"], retarget["world_from_carton_source"])
    np.testing.assert_array_equal(raw["world_right_hand21"], retarget["source_right_hand21"])
    model = load_scene(model_path)
    layout = Layout(
        "wrist_free", "carton_free", "table", tuple(f"right_finger{i}_tip" for i in range(1, 6)),
        tuple(model.joint(int(joint_id)).name for joint_id in model.actuator_trnid[:, 0]),
    )
    arrays = dict(
        frames=raw["frames"], time_s=retarget["source_nominal_time_s"],
        wrist=matrix_to_pose(retarget["target_wrist"]), fingers=retarget["target_finger_q"],
        object=matrix_to_pose(raw["world_from_carton"]), tips=raw["world_right_hand21"][:, [4, 8, 12, 16, 20]],
        initial_qpos=retarget["sim_qpos"][0], initial_qvel=retarget["sim_qvel"][0],
        initial_ctrl=retarget["finger_ctrl"][0],
    )
    return write_reference(
        model_path, arrays, layout, WristServo(**report["wrist"]), output,
        source_id=source["sequence"], object_id=source["object_id"],
        world_frame="HO-Cap tag1, source world retained",
        inputs={"retarget_report": file_pin(report_path), "retarget_trace": file_pin(trace_path),
                "source_report": file_pin(source_report_path), "source_poses": file_pin(source_path)},
    )

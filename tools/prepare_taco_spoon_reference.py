"""Prepare the observed pickup and continuous reorientation prefix for development."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import imageio.v2 as imageio
import numpy as np
import trimesh

from supermimic_research.artifacts import file_pin
from supermimic_research.ego.wuji_sdk_retarget import right_hand_angles
from supermimic_research.strict_json import write_json


def read_member(folder, archive, sequence, name):
    with ZipFile(folder / f"{archive}.zip") as z:
        member = f"{archive}/{sequence}/{name}.npy"
        return np.load(io.BytesIO(z.read(member)), allow_pickle=False)


def run(folder):
    reviewed = folder / "spoon_006"
    sequence = json.loads((reviewed / "report.json").read_bytes())["sequence"]
    hands = read_member(folder, "Hand_Poses_3D", sequence, "hand_joints")
    tool = read_member(folder, "Object_Poses", sequence, "tool_025")
    frames = np.arange(108)
    right = hands[frames, 1].copy()
    with np.load(reviewed / "source.npz", allow_pickle=False) as checked:
        np.testing.assert_array_equal(right[checked["frames"]], checked["world_hand21"][:, 1])
        np.testing.assert_array_equal(tool[checked["frames"]], checked["world_tool"])
    with imageio.get_reader(reviewed / "21218078.mp4") as video:
        assert video.get_meta_data()["fps"] == 30.0 and video.count_frames() == len(tool)
    raw_mesh = folder / "taco_meshes/025_cm.obj"
    mesh = trimesh.load_mesh(raw_mesh, process=False)
    mesh.apply_scale(.01)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    angles = right_hand_angles(right)
    dest = folder / "spoon_development_prefix"
    dest.mkdir(exist_ok=True)
    visual, hull = dest / "spoon_m.obj", dest / "spoon_hull_m.obj"
    mesh.export(visual, digits=12)
    mesh.convex_hull.export(hull, digits=12)
    poses = dest / "poses.npz"
    np.savez_compressed(poses, frames=frames, world_from_carton=tool[frames], world_right_hand21=right)
    sdk = dest / "sdk.npz"
    np.savez_compressed(sdk, finger_q=angles)
    report = dest / "source.json"
    write_json(report, dict(sequence=sequence, source_dataset="taco", export_sequence="spoon_adjustment_20230917_006",
               source_attribution="TACO, (put in, spoon, plate), 20230917_006",
               object_id="spoon_025", source_poses=file_pin(poses), geometry=dict(source=file_pin(visual), hull=file_pin(hull)),
               source_archives=[file_pin(folder / name) for name in ("Hand_Poses_3D.zip", "Object_Poses.zip")],
               raw_mesh=file_pin(raw_mesh), generator=file_pin(folder / "taco_joint_convention.txt"),
               projection_check=file_pin(reviewed / "projection_views.json"), pose_check=file_pin(reviewed / "rotation.json")))
    write_json(dest / "development.json", dict(source=file_pin(report), angles=file_pin(sdk), joint_count=20,
               role="development, continuous reorientation; stable-to-stable regrasp unverified",
               source_frames=[0, 107], reorientation_frames=[62, 85], fps=30, hand_index=1,
               joint_order="generator _JOINT_REORDER, wrist then thumb/index/middle/ring/little",
               geometry_scope="Nominal horizontal support at initial hull bottom; left hand and plate absent from simulated prefix.",
               source_pose_units="metres", raw_mesh_to_metres=.01))


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "runs/multiskill_intake_v1")

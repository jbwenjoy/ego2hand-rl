"""Create reusable SDK finger angle references in acquisition order, before any RL."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from supermimic_research.artifacts import file_pin
from supermimic_research.ego.wuji_sdk_retarget import right_hand_angles
import wuji_sdk

out = Path(__file__).resolve().parent
root = out.parents[1]
split = root / "configs/sdk_shared_pick_place_split.json"
source = out / "source"
camera = "105322251564"
cal = root / "runs/ego_retarget_goal_review_v1/hocap/calibration/extrinsics"
report = []
for role in ("training", "heldout"):
    for obj, seq, first, last in json.loads(split.read_bytes())[role]:
        poses = np.load(source / seq / "poses_o.npy", allow_pickle=False)
        meta_files = list(out.glob("metadata/" + seq + "/meta.yaml"))
        if not meta_files:
            meta_files = list((root / "runs").glob("*/intake/" + seq + "/meta.yaml"))
        if not meta_files:
            meta_files = [cal.parents[1] / seq / "meta.yaml"]
        meta = yaml.safe_load(meta_files[0].read_bytes())
        extrinsics = yaml.safe_load((cal / meta["extrinsics"]).read_bytes())["extrinsics"]
        def transform(key):
            return np.vstack([np.asarray(extrinsics[key]).reshape(3, 4), [0, 0, 0, 1]])
        world_cam = np.linalg.solve(transform("tag_1"), transform(camera))
        hand = []
        slot = meta["object_ids"].index(obj)
        for frame in range(first, last+1):
            with np.load(source / seq / camera / f"label_{frame:06}.npz") as data:
                pose = world_cam @ data["obj_poses"][slot]
                np.testing.assert_allclose(pose[:3,3], poses[slot,frame,4:], atol=1e-6, rtol=0)
                np.testing.assert_allclose(pose[:3,:3], Rotation.from_quat(poses[slot,frame,:4]).as_matrix(), atol=1e-6, rtol=0)
                hand.append(data["hand_joints_3d"][0] @ world_cam[:3,:3].T + world_cam[:3,3])
        angles = right_hand_angles(hand)
        dest = out / "references" / role / (seq.replace("/", "_") + "_" + obj + ".npz")
        dest.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest, frames=np.arange(first,last+1), world_right_hand21=hand, sdk_finger_q=angles)
        report.append(dict(role=role, sequence=seq, object=obj, frames=len(angles), reference=file_pin(dest)))
(out / "sdk.json").write_text(json.dumps(dict(split=file_pin(split), sdk=file_pin(wuji_sdk.__file__),
                                            references=report), indent=2)+"\n")
print("SDK reference frames:", sum(r["frames"] for r in report))

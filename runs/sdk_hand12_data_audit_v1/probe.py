"""Screen replacement candidates by source pose and geometry, without robot rollout."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path[:0] = [str(root / "tools"), str(root / "runs/hocap_supplementary_reservation_v1")]
from choose_hocap_source_window import candidate_bounds
import fetch

fetch.DATA = out / "source"
fetch.configure()
sequence_rows = json.loads((out / "report.json").read_bytes())["sequences"]
objects = ("G09_1", "G19_3", "G21_2")
rows = []
for obj in objects:
    mesh_path, = fetch.get("models", [f"models/{obj}/cleaned_mesh_10000.obj"])
    mesh = trimesh.load_mesh(mesh_path, process=False)
    for s in sequence_rows:
        if s["sides"] != ["right"] or s["task"] != 1 or obj not in s["objects"]:
            continue
        pose_path, = fetch.get("poses", [s["sequence"] + "/poses_o.npy"])
        poses = np.load(pose_path, allow_pickle=False)
        bounds, reason = candidate_bounds(poses, s["objects"].index(obj), mesh.convex_hull.vertices)
        rows.append(dict(sequence=s["sequence"], object=obj, bounds=bounds, exclusion=reason))
        (out / "source_motion.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(s["sequence"], obj, reason or bounds["peak_relative_bottom_clearance_mm"], flush=True)

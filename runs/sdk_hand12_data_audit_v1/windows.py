"""Check detached endpoints and fingertip proximity on source data only."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path[:0] = [str(root / "tools"), str(root / "runs/hocap_supplementary_reservation_v1")]
import fetch
from choose_hocap_source_window import select_window

fetch.DATA = out / "source"
fetch.configure()
scenes = {s["sequence"]: s for s in json.loads((out / "report.json").read_bytes())["sequences"]}


def inspect(row):
    seq, obj, bounds = row["sequence"], row["object"], row["bounds"]
    poses = np.load(fetch.DATA / seq / "poses_o.npy", allow_pickle=False)
    mesh = trimesh.load_mesh(fetch.DATA / "models" / obj / "cleaned_mesh_10000.obj", process=False)
    paths = fetch.get("labels", [f"{seq}/105322251564/label_{i:06}.npz"
                                for i in range(bounds["probe_first"], bounds["probe_last"] + 1)])
    window, reason = select_window(bounds, poses, scenes[seq]["objects"].index(obj), mesh, paths)
    result = dict(sequence=seq, object=obj, window=window, exclusion=reason)
    print(seq, obj, reason or window["count"], flush=True)
    return result


rows = json.loads((out / "source_motion.json").read_bytes())
assert len(rows) == 9
with ThreadPoolExecutor(3) as pool:
    results = list(pool.map(inspect, [r for r in rows if r["bounds"]]))
(out / "windows.json").write_text(json.dumps(results, indent=2) + "\n")

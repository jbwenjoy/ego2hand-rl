"""Materialize CRC-checked source windows for the frozen shared-policy cohort."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import yaml

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path[:0] = [str(root / "tools"), str(root / "runs/hocap_supplementary_reservation_v1")]
import fetch
from stage_hocap_development_window import stage

fetch.DATA = out / "source"
fetch.configure()
split = json.loads((root / "configs/sdk_shared_pick_place_split.json").read_bytes())
fetch.get("calibration", ["calibration/extrinsics/extrinsics_20231014.yaml",
                          "calibration/intrinsics/105322251564.yaml",
                          "calibration/intrinsics/hololens_kv5h72.yaml",
                          *[f"calibration/mano/subject_{n}.yaml" for n in (1,2,3,4,9)]])


def prepare(job):
    role, (obj, seq, first, last) = job
    target = out / "staged" / role / seq.replace("/", "_")
    if (target / "report.json").is_file():
        return
    subject = seq.split("/")[0]
    meta, = fetch.get(subject, [seq + "/meta.yaml"])
    pv = yaml.safe_load(meta.read_bytes())["hololens"]["serial"]
    fetch.get("poses", [f"{seq}/poses_{k}.npy" for k in ("m", "pv")])
    fetch.get(subject, [f"{seq}/{pv}/color_{i:06}.jpg" for i in range(first, last+1)])
    stage(fetch.DATA, seq, obj, first, last, target)
    print(role, seq, obj, first, last, flush=True)


with ThreadPoolExecutor(3) as pool:
    list(pool.map(prepare, [(role, row) for role in ("training","heldout") for row in split[role]]))

"""Audit all published sequence metadata before selecting any new training split."""
import concurrent.futures
import json
from pathlib import Path
import sys
import zlib

import yaml

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "runs/hocap_supplementary_reservation_v1"))
import fetch

out = Path(__file__).resolve().parent
fetch.DATA = out / "metadata"
fetch.configure()
cached = [fetch.HELPERS / "hocap", fetch.ROOT / "intake",
          root / "runs/phase2_source_selection_v1/intake"]
targets = ["G04_2", "G15_2", "G07_2"]


def inspect(participant):
    rows = json.loads(fetch.index_file(participant).read_bytes())
    members = [r for r in rows if r[0].endswith("/meta.yaml")]
    missing = []
    local = {}
    for name, size, _, _, crc, _ in members:
        for base in [*cached, fetch.DATA]:
            path = base / name
            if path.is_file():
                data = path.read_bytes()
                if len(data) == size and zlib.crc32(data) == crc:
                    local[name] = path
                    break
        if name not in local:
            missing.append(name)
    if missing:
        fetch.get(participant, missing)
    result = []
    for name, *_ in members:
        meta = yaml.safe_load(local.get(name, fetch.DATA / name).read_bytes())
        result.append(dict(sequence=name.rsplit("/", 1)[0], sides=meta["mano_sides"],
                           objects=meta["object_ids"], task=meta["task_id"]))
    return result


with concurrent.futures.ThreadPoolExecutor(3) as pool:
    sequences = sum(pool.map(inspect, [f"subject_{n}" for n in range(1, 10)]), [])
candidates = {obj: [s["sequence"] for s in sequences if obj in s["objects"]
                    and s["sides"] == ["right"] and s["task"] == 1] for obj in targets}
(out / "report.json").write_text(json.dumps(dict(sequences=sequences, candidates=candidates),
                                            indent=2) + "\n")
print(len(sequences), candidates)

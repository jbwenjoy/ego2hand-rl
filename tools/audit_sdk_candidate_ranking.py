"""Compare frozen ensemble choices with measured local outcomes on reserved development starts."""
import json
from pathlib import Path
import numpy as np

from fit_phase2_local_dynamics import read_groups, witness_cost
from phase2_rollout_model import rollout
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def main():
    plan=json.loads(Path("configs/sdk_shared_local_model.json").read_bytes())
    split=json.loads(Path(plan["split"]).read_bytes())
    folder=Path("runs/sdk_shared_world_model_fit_v1")
    files=[folder/f"priv0_w{plan['width']}_seed{seed}.npz" for seed in plan["seeds"]]
    weights=[]
    for path in files:
        with np.load(path) as f:
            weights.append(dict(f))
    rows=[]
    for obj,seq,_,_ in split["training"]:
        source=Path("runs/sdk_shared_action_branches_v1")/seq.replace("/","_")
        for i,g in enumerate(read_groups(source,False)):
            if i%5!=4: continue
            scores,stops=[],[]
            for w in weights:
                poses,logits=rollout(w,g["x"][0,0].astype("f4"),g["action"].astype("f4"),g["exog"][0].astype("f4"))
                scores.append(witness_cost(poses,g))
                stops.append((logits>=0).any(axis=1))
            selected=int(np.lexsort((np.arange(len(poses)),np.mean(scores,axis=0),np.mean(stops,axis=0)>.5))[0])
            valid=g["valid"].all(1)&~g["stop"].any(1)
            actual=g["x"][:,1:,53:60].copy()
            actual[~valid]=[0,0,0,1,0,0,0]
            measured=np.sqrt(witness_cost(actual,g))
            def metric(index):
                return float(measured[index]) if valid[index] else None
            rows.append(dict(object=obj,seq=seq,frame=g["frame"],selected=selected,valid=int(valid.sum()),
                        nominal_error_mm=metric(0),chosen_error_mm=metric(selected),
                        best_available_error_mm=float(measured[valid].min()) if valid.any() else None))
    compared=[r for r in rows if r["nominal_error_mm"] is not None and r["chosen_error_mm"] is not None]
    write_json(folder/"local_ranking.json",dict(weights=[file_pin(p) for p in files],rows=rows,
        completed_comparisons=len(compared), total_groups=len(rows),
        mean_improvement_mm=float(np.mean([r["nominal_error_mm"]-r["chosen_error_mm"] for r in compared])) if compared else None,
        mean_available_improvement_mm=float(np.mean([r["nominal_error_mm"]-r["best_available_error_mm"] for r in compared])) if compared else None))


if __name__=="__main__":
    main()

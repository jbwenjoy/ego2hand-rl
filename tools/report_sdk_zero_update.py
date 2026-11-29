"""Read the six pre-adaptation endpoints, including support during early-stopped prefixes."""
from pathlib import Path
import argparse
import json
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def main(steps,include_world_model,object_id):
    split=read(Path("configs/sdk_shared_pick_place_split.json"))
    study=Path("runs/sdk_shared_comparison_v2")
    outputs=[]
    arms=["cold","shared"]+(["world_model"] if include_world_model else [])
    for obj,seq,_,_ in split["heldout"]:
        if object_id and obj!=object_id: continue
        source=Path("runs/sdk_shared_cohort_table_v2/heldout")/seq.replace("/","_")
        contract=read(source/"stages/contract.json")
        cfg=contract["config"]
        mass=read(next(source.rglob("export.json")))["physics"]["mass_kg"]
        with np.load(source/"stages/source_intervals.npz") as f:
            air=f["airborne_intervals"].astype(bool)
        for arm in arms:
            folder=Path("runs/sdk_shared_world_model_comparison_v1") if arm=="world_model" else study
            ledger={row["job"]:row for row in read(folder/"jobs.json") if row["status"]=="completed"}
            stream="shared" if arm=="world_model" else arm
            method="world_model" if arm=="world_model" else "actor"
            label=f"{obj}_{stream}_{steps}_eval"
            if label not in ledger:
                continue
            path=folder/Path(ledger[label]["receipt"]["path"]).parent.name/(method+"_result.json")
            report=read(path)
            n=report["executed"]
            with np.load(path.with_name(method+".npz")) as f:
                loads=f["substep_contacts"].reshape(n,40,6).mean(axis=1)[:,:2]/(mass*9.81)
            supported=(loads[:,0]>=cfg["minimum_normal_load_bodyweights"])&(loads[:,1]<cfg["maximum_airborne_table_load_bodyweights"])
            outputs.append(dict(object=obj,sequence=seq,arm=arm,executed=n,source_intervals=len(air),
                           measured_supported_air=int((supported&air[:n]).sum()),observed_source_air=int(air[:n].sum()),
                           full_source_air=int(air.sum()),lift_mm=report["metrics"]["peak_observed_lift_mm"],
                           target_lift_mm=report["metrics"]["peak_source_lift_mm"],
                           cause=report["stop"]["termination_causes"],qualified=report["formal"]["qualified"],
                           repeat_error=report["repeat_state_max_error"]))
    if len(outputs)==len(arms)*(1 if object_id else len(split["heldout"])):
        name="zero_target_results.json" if not steps and not include_world_model and not object_id else f"observed_{object_id or 'all'}_{steps}_{len(arms)}arms.json"
        (study/name).write_text(json.dumps(outputs,indent=2,allow_nan=False)+"\n")
    for r in outputs:
        print(r["object"],r["arm"],r["executed"],r["source_intervals"],round(r["lift_mm"],2),
              r["measured_supported_air"],r["observed_source_air"],r["full_source_air"],r["cause"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=0)
    parser.add_argument("--include-world-model",action="store_true")
    parser.add_argument("--object")
    args=parser.parse_args()
    main(args.steps,args.include_world_model,args.object)

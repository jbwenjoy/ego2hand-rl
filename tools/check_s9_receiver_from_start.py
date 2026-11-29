"""Run both fixed S9 actor checkpoints from the original scene reset, with no handover."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from run_phase2_online_development import main as evaluate
from supermimic_research.artifacts import file_pin, verify_file_pin
from supermimic_research.runtime.flash_quality import STATES
from supermimic_research.strict_json import write_json


def read(path):
    return json.loads(path.read_bytes())


def main(out):
    formal=Path("runs/phase2_final_comparison_v1")
    fit=Path("runs/s9_receiver_fit_v1")
    previous=formal/"subject_9_shared_actor_418560_eval_a1"
    binding=read(formal/"subject_9_shared_actor_418560_eval_binding.json")
    subject=formal/"subject_9"
    parquet,=(subject/"input").rglob("data.parquet")
    actors={"original":read(previous/"inputs.json")["actor"],"fitted":read(fit/"fit.json")["checkpoint"]}
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"plan.json",dict(actors=actors,evaluator=file_pin(__file__),subject="subject_9",
        start_local_frame=0,original_reference= file_pin(previous/"actor_result.json"),
        scope="Same seen source, frozen actors, no teacher actions, no new training and no modeled corrections."))
    rules=read(subject/"stages/contract.json")["config"]
    with np.load(subject/"stages/source_intervals.npz") as data:
        air=data["airborne_intervals"]
    rows=[]
    initial=None
    for name,pin in actors.items():
        ck=verify_file_pin(pin)
        branch=out/name
        local=out/(name+"_binding.json")
        write_json(local,dict(binding,actor_sha256=pin["sha256"],methods=["actor"],stream=name))
        evaluate(SimpleNamespace(config=Path("configs/phase2_online_development.json"),formal_binding=local,
            checkpoint=ck,parquet=parquet,protocol=Path("configs/hocap_carton_evaluation.json"),
            out=branch,models=Path("runs/phase2_contact6_online_models_v1")))
        res=read(branch/"actor_result.json")
        with np.load(branch/"actor.npz") as z:
            if initial is None:
                initial={k:z[k][0] for k in STATES}
            for k in STATES:
                np.testing.assert_array_equal(z[k][0],initial[k])
            if name=="original":
                with np.load(previous/"actor.npz") as archive:
                    for k in (*STATES,"actor_residual_executed","substep_contacts"):
                        np.testing.assert_array_equal(z[k],archive[k])
            sub=z["substep_contacts"].reshape(-1,40,6)
            hand,table=sub[:,:,:2].mean(1).T/(.15*9.81)
            loaded=(hand>=rules["minimum_normal_load_bodyweights"]) & (sub[:,:,2].max(1)>0)
            free=loaded & (table<rules["maximum_airborne_table_load_bodyweights"])
            moving=air[:len(free)]
            row=dict(name=name,executed=res["executed"],total=res["source_intervals"],first_loaded_interval=
                int(loaded.argmax()) if loaded.any() else None,loaded_intervals=int(loaded.sum()),
                source_air_observed=int(moving.sum()),source_air_total=int(air.sum()),source_air_supported=int((free & moving).sum()),
                all_table_unloaded_and_hand_loaded=int(free.sum()),peak_lift_mm=res["metrics"]["peak_observed_lift_mm"],
                release=res["formal"]["original"]["heldout_gates"]["release"],qualified=res["formal"]["qualified"],
                termination=res["stop"],independent_state_delta=res["repeat_state_max_error"],result=file_pin(branch/"actor_result.json"))
            assert res["repeat_state_max_error"]==0 and res["formal"]["repeats"][0]["source_intervals"]==res["executed"]
            rows.append(row)
    write_json(out/"comparison.json",dict(rows=rows,identical_initial_state=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)

"""Measure a fixed shared checkpoint on all six training acquisitions without target updates."""
import argparse
from pathlib import Path
import itertools
import sys
import numpy as np

from run_phase2_final_comparison import ROOT, Jobs, read, store
from compare_sdk_shared_cohort import wait_for_shared
from supermimic_research.artifacts import file_pin


def coverage(training,steps):
    plan=read(ROOT/"configs/sdk_shared_pick_place_budget.json")
    split=read(ROOT/plan["split"])
    actor=training/"checkpoints"/f"policy_{steps}.safetensors"
    wait_for_shared(training,actor.with_name(f"paired_{steps}.json"))
    actor_pin=file_pin(actor)
    out=ROOT/f"runs/sdk_shared_training_coverage_{steps}_v1"
    out.mkdir(exist_ok=True)
    jobs=Jobs(out)
    rows=[]
    for obj,seq,_,_ in split["training"]:
        stem=seq.replace("/","_")
        directory=ROOT/"runs/sdk_shared_cohort_table_v2/training"/stem
        parquet,=directory.rglob("data.parquet")
        manifest=read(parquet.with_name("export.json"))
        assert manifest["original_sequence"]==seq and manifest["phase_scope"]=="training/development"
        filename=f"sdk_shared_checkpoint_check_{steps}_v1" if steps!=418560 else "sdk_shared_first_checkpoint_check_v1"
        older=ROOT/"runs"/filename/"seen_demo_a1/actor_result.json"
        reuse=False
        if older.is_file():
            inputs=read(older.with_name("inputs.json"))
            reuse=inputs["actor"]["sha256"]==actor_pin["sha256"] and inputs["reference"]["sha256"]==file_pin(parquet)["sha256"]
        if reuse:
            score_path=older
        else:
            config=out/(stem+".json")
            store(config,dict(methods=["actor"],contact_ms=6,sim_profile=plan["contact_profile"],horizon=3,
                              actor_sha256=actor_pin["sha256"],sequence=manifest["sequence"]))
            folder=out/"{attempt}"
            score_path=jobs.run(stem,[sys.executable,"-u","tools/run_phase2_online_development.py","--config",config,
                "--protocol",ROOT/plan["quality"],"--parquet",parquet,"--models",out,"--checkpoint",actor,
                "--out",folder],folder/"actor_result.json")
        result=read(score_path)
        if result["repeat_state_max_error"]!=0:
            raise ValueError("Development command replay differs")
        with np.load(score_path.with_name("actor.npz")) as f:
            load=f["substep_contacts"].reshape(result["executed"],40,6).mean(axis=1)
        mass=manifest["physics"]["mass_kg"]
        carry=(load[:,0]>=.1*mass*9.81)&(load[:,1]<.05*mass*9.81)
        longest=max((sum(1 for _ in segment) for yes,segment in itertools.groupby(carry) if yes),default=0)
        rows.append(dict(sequence=seq,object=obj,executed=result["executed"],total=result["source_intervals"],
                         height_mm=result["metrics"]["peak_observed_lift_mm"],source_height_mm=result["metrics"]["peak_source_lift_mm"],
                         longest_consecutive_support_intervals=longest,release_passed=result["gates"]["release"],
                         position_rms_mm=result["metrics"]["prefix_position_rms_mm"],repeat_state_error=result["repeat_state_max_error"],
                         score=file_pin(score_path)))
        store(out/"coverage.json",dict(steps=steps,actor=actor_pin,rows=rows,scope="Seen acquisitions, no assistance, development diagnostic"))
        print(seq, result["executed"],longest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("training",type=Path)
    p.add_argument("steps",type=int)
    args=p.parse_args()
    coverage(args.training.resolve(),args.steps)

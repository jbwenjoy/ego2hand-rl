"""Evaluate the dynamics intervention on the exact checkpoints used by shared actor inference."""
import argparse
import fcntl
import sys
from pathlib import Path

from run_phase2_final_comparison import Jobs, read, store, ROOT
from supermimic_research.artifacts import file_pin


def main(budgets=None,objects=None):
    comparison=ROOT/"runs/sdk_shared_comparison_v2"
    parent_plan=read(ROOT/"configs/sdk_shared_pick_place_budget.json")
    model_plan=ROOT/"configs/sdk_shared_local_model.json"
    plan=read(model_plan)
    budgets=parent_plan["target_budgets"] if budgets is None else budgets
    if not set(budgets)<=set(parent_plan["target_budgets"]):
        raise ValueError("Select registered target budgets")
    models=ROOT/"runs/sdk_shared_world_model_fit_v1"
    out=ROOT/"runs/sdk_shared_world_model_comparison_v1"
    out.mkdir(exist_ok=True)
    params={k:plan[k] for k in ("horizon","decision_period","axes","pulse","seeds")}
    cfg=dict(**params,methods=["world_model"],sim_profile=parent_plan["contact_profile"],contact_ms=6,report_sdk_tip_tracking=True)
    config=out/"cfg.json"
    store(config,cfg)
    weights=[file_pin(models/f"priv0_w{plan['width']}_seed{seed}.npz") for seed in plan["seeds"]]
    jobs=Jobs(out)
    targets=read(ROOT/plan["split"])["heldout"]
    if objects and not set(objects)<={row[0] for row in targets}:
        raise ValueError("Select held-out object IDs from the registered split")
    for obj,seq,_,_ in targets:
        if objects and obj not in objects:
            continue
        source=ROOT/plan["cohort"]/"heldout"/seq.replace("/","_")
        reference,=source.rglob("data.parquet")
        for step in budgets:
            label=f"{obj}_shared_{step}_eval"
            failed=comparison/(label+"_nonfinite.json")
            if failed.is_file():
                store(out/(label+"_nonfinite.json"),read(failed))
                continue
            actor_result=next(Path(j["receipt"]["path"]) for j in reversed(read(comparison/"jobs.json"))
                              if j["job"]==label and j["status"]=="completed")
            original=read(comparison/(label+"_binding.json"))
            actor=Path(read(actor_result.with_name("inputs.json"))["actor"]["path"])
            if original["actor_sha256"]!=file_pin(actor)["sha256"] or original["parquet_sha256"]!=file_pin(reference)["sha256"]:
                raise ValueError(f"Shared actor pairing mismatch at {obj} {step}")
            binding=out/(label+"_binding.json")
            store(binding,dict(original,methods=["world_model"],world_model_plan=file_pin(model_plan),
                               ensemble=weights,shared_actor_score=file_pin(actor_result)))
            folder=out/"{attempt}"
            jobs.run(label,[sys.executable,"-u","tools/run_phase2_online_development.py","--config",config,
                     "--protocol",ROOT/parent_plan["quality"],"--parquet",reference,"--models",models,
                     "--checkpoint",actor,"--out",folder,"--formal-binding",binding],folder/"world_model_result.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,nargs="+")
    parser.add_argument("--objects",nargs="+")
    args=parser.parse_args()
    directory=ROOT/"runs/sdk_shared_world_model_comparison_v1"
    directory.mkdir(exist_ok=True)
    with (directory/".queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.steps,args.objects)

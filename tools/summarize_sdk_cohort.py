"""Audit complete native endpoints and count unique qualified source motions at matched budgets."""
from datetime import datetime
import argparse
from pathlib import Path
import numpy as np

from summarize_phase2_final import ROOT, read, checked, audit_result
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def summarize(pretrain,interruption):
    plan=read(ROOT/"configs/sdk_shared_pick_place_budget.json")
    split=read(ROOT/plan["split"])
    cohort=ROOT/"runs/sdk_shared_cohort_table_v2"
    baseline=ROOT/"runs/sdk_shared_comparison_v2"
    model_study=ROOT/"runs/sdk_shared_world_model_comparison_v1"
    jobs=read(baseline/"jobs.json")
    wm_jobs=read(model_study/"jobs.json")
    successful=lambda rows: {r["job"]:r for r in rows if r["status"]=="completed"}
    ordinary,assisted=successful(jobs),successful(wm_jobs)
    refs=[(cohort/"training"/s.replace("/","_")/"loader.json") for _,s,_,_ in split["training"]]
    targets=[cohort/"heldout"/s.replace("/","_") for _,s,_,_ in split["heldout"]]
    branch_receipts=[read(p) for p in (ROOT/"runs/sdk_shared_action_branches_v1").glob("*/inputs.json")]
    if {r["reference_sequence"] for r in branch_receipts}!={s for _,s,_,_ in split["training"]}:
        raise ValueError("Model acquisition sources do not match the six training references")
    model_time=sum(r["seconds"] for r in branch_receipts)
    # A terminated warm-up consumed at least one and at most two real steps.
    successful_branch_steps=sum(r["attempted_native_steps"] for r in branch_receipts)
    warm_failures=sum(len(r["unreachable"]) for r in branch_receipts)
    warm_steps=read(ROOT/"configs/sdk_shared_local_model.json")["warm_steps"]
    model_steps=[successful_branch_steps+warm_failures,successful_branch_steps+warm_steps*warm_failures]
    fits=list((ROOT/"runs/sdk_shared_world_model_fit_v1").glob("priv0_w512_seed*.json"))
    if len(fits)!=3:
        raise ValueError("Incomplete model ensemble")
    model_time+=sum(read(p)["seconds"] for p in fits)
    force_jobs=[j for j in jobs if "_force_" in j["job"]]
    recovery=read(interruption) if interruption else {}
    shared_cost=read(pretrain/"process_wall.json")["wall_seconds"]+recovery.get("prior_wall_seconds_at_least",0.)
    shared_steps=plan["shared_native_steps"]+recovery.get("native_steps_discarded_at_least",0)
    if read(pretrain/"result.json")["learner_steps"]!=plan["shared_native_steps"]:
        raise ValueError("Shared model did not finish the specified budget")
    target_cost=sum(read(s/"loader.json")["seconds"] for s in targets)+sum(j["wall_s"] for j in force_jobs)
    rows=[]; curves={}
    for arm in ("cold","shared","shared_world_model"):
        warm=arm!="cold"
        use_model=arm=="shared_world_model"
        stream="shared" if warm else "cold"
        init_cost=(shared_cost+sum(read(p)["seconds"] for p in refs)) if warm else 0.
        fixed_cost=target_cost+init_cost+(model_time if use_model else 0.)
        ever=set()
        checkpoints=[]
        eval_seconds=0.
        for step in plan["target_budgets"]:
            epoch=[]
            train_elapsed=0.
            for obj,seq,_,_ in split["heldout"]:
                label=f"{obj}_{stream}_{step}_eval"
                folder=model_study if use_model else baseline
                source=cohort/"heldout"/seq.replace("/","_")
                export=read(next(source.rglob("export.json")))
                if step:
                    job=ordinary[f"{obj}_{stream}_train"]
                    t=checked(job["receipt"])
                    if read(t)["learner_steps"]!=plan["target_budgets"][-1]:
                        raise ValueError("Incomplete adaptation")
                    actor=t.parent/"checkpoints"/f"policy_{step}.safetensors"
                    elapsed=actor.stat().st_mtime-datetime.fromisoformat(job["started_at"]).timestamp()
                    if not 0<=elapsed<=job["wall_s"]+2:
                        raise ValueError("Checkpoint time outside training process lifetime")
                    train_elapsed+=job["wall_s"] if step==plan["target_budgets"][-1] else elapsed
                failed=folder/(label+"_nonfinite.json")
                if failed.exists():
                    item=dict(passed=False,reason="nonfinite actor",record=file_pin(failed))
                else:
                    job=(assisted if use_model else ordinary)[label]
                    result=checked(job["receipt"])
                    endpoint=read(result)
                    binding=read(checked(endpoint["formal"]["binding"]))
                    inputs=read(result.with_name("inputs.json"))
                    if inputs["actor"]["sha256"]!=binding["actor_sha256"] or inputs["reference"]["sha256"]!=binding["parquet_sha256"]:
                        raise ValueError("Scored actor or reference differs from the paired binding")
                    if use_model:
                        expected=[p["sha256"] for p in binding["ensemble"]]
                        if len(expected)!=3 or [p["sha256"] for p in inputs["models"]]!=expected:
                            raise ValueError("Scored world-model ensemble differs from the paired binding")
                        for pin in inputs["models"]:
                            checked(pin)
                    elif inputs["models"]:
                        raise ValueError("Actor-only endpoint used a dynamics model")
                    if step and binding["actor_sha256"]!=file_pin(actor)["sha256"]:
                        raise ValueError("Wrong adapted actor")
                    if use_model and binding["actor_sha256"]!=read(baseline/(label+"_binding.json"))["actor_sha256"]:
                        raise ValueError("World model and policy used different checkpoints")
                    if binding["parquet_sha256"]!=file_pin(next(source.rglob("data.parquet")))["sha256"]:
                        raise ValueError("Wrong target reference")
                    src=read(checked(export["raw_source"]))
                    with np.load(checked(src["source_poses"])) as data:
                        truth=data["world_from_carton"]
                        item=audit_result(result,binding,truth,data["frames"],truth[0,:3,3],
                                          source/"stages/contract.json",require_force=False)
                    adjudicated=endpoint["formal"]["original"]
                    stage_keys=("complete","contact_during_demonstrated_motion","hand_support_in_air","release")
                    functional=all(adjudicated["heldout_gates"][k] for k in stage_keys)
                    with np.load(result.with_name(endpoint["method"]+".npz")) as trace, np.load(source/"stages/source_intervals.npz") as masks:
                        loads=trace["substep_contacts"].reshape(item["executed"],40,6).mean(axis=1)
                        loads/=9.81*export["physics"]["mass_kg"]
                        config=read(source/"stages/contract.json")["config"]
                        support=(loads[:,0]>=config["minimum_normal_load_bodyweights"]) & (loads[:,1]<config["maximum_airborne_table_load_bodyweights"])
                        air=masks["airborne_intervals"].astype(bool)
                        observed=air[:len(support)]
                        item.update(source_airborne_intervals=int(air.sum()),observed_source_airborne_intervals=int(observed.sum()),
                                    supported_source_airborne_intervals=int((support&observed).sum()))
                    item.update(force_certified=binding["force_validated"],record=file_pin(result),
                                numerical_pass_before_force=adjudicated["numerical_pass"],functional_stages_passed=functional)
                    eval_seconds+=job["wall_s"]
                if item["passed"]:ever.add(obj)
                epoch.append(bool(item["passed"]))
                rows.append(dict(method=arm,object=obj,sequence=seq,step=step,**item))
            allocated=fixed_cost+train_elapsed+eval_seconds
            gpu_seconds=sum(j["wall_s"] for j in force_jobs if j["gpu"])+train_elapsed+(shared_cost if warm else 0.)
            n_native=step*len(targets)+(shared_steps if warm else 0)
            checkpoints.append(dict(adaptation_steps_per_target=step,qualified_at_endpoint=sum(epoch),
                               unique_qualified_so_far=len(ever),targets=len(targets),allocated_measured_seconds=allocated,
                               training_native_steps_at_least=n_native,
                               model_sampling_native_steps=model_steps if use_model else [0,0],
                               allocated_gpu_hours=gpu_seconds/3600,
                               measured_seconds_per_unique_success=allocated/len(ever) if ever else None))
        curves[arm]=checkpoints
    write_json(baseline/"audited_outcomes.json",dict(rows=rows,cost_curves=curves,
          model_collection_and_fit_s=model_time,shared_pretraining_process_s=shared_cost,interruption=recovery,
          measured_scope="From prepared SDK references. Includes native loader, passive certificates, shared pretraining where used, target training and endpoint evaluation. World model also includes timed branches and fit. Source discovery, raw downloads, kinematic export, human review and diagnostic-only jobs excluded. Deployment costs allocated per method; physically shared experiments counted once within each method."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-folder",type=Path,default=ROOT/"runs/sdk_shared_train_v2")
    parser.add_argument("--interruption",type=Path)
    a=parser.parse_args()
    summarize(a.shared_folder,a.interruption)

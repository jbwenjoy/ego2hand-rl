"""Audit sealed endpoints and compute standalone deployment cost curves from completed receipts (WSL)."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def checked(pin):
    path=Path(pin["path"].replace("D:\\","/mnt/d/").replace("\\","/"))
    if file_pin(path)["sha256"]!=pin["sha256"]:
        raise ValueError(f"Digest mismatch for {path}")
    return path


def audit_result(path, binding, source, frame_ids, obj0, stage, *, require_force=True):
    r=read(path)
    formal=r["formal"]
    assert read(checked(formal["binding"]))==binding
    if require_force:
        assert binding["force_validated"]
    assert binding["stage_sha256"]==file_pin(stage)["sha256"]
    assert r["executed"]<=r["source_intervals"]==len(frame_ids)-1
    assert len(formal["repeats"])>=1 and r["repeat_state_max_error"]==0
    assert formal["original"]["source_intervals"]==formal["repeats"][0]["source_intervals"]==r["executed"]
    assert formal["qualified"]==bool(binding["force_validated"] and formal["original"]["numerical_pass"] and len(formal["repeats"])==2 and
                                       all(v["numerical_pass"] for v in formal["repeats"]))
    with np.load(path.with_name(r["method"]+".npz")) as z:
        n=r["executed"]
        assert len(z["body_q"])==n+1 and len(z["substep_contacts"])==40*n and len(z["actor_residual_executed"])==n
        for k in ("joint_f","joint_target_pos","joint_target_vel"):
            assert len(z["command_"+k])==40*n and np.isfinite(z["command_"+k]).all()
        ids=np.where(np.linalg.norm(z["body_q"][0,:,:3]-obj0,axis=1)<2e-6)[0]
        i,=[i for i in ids if (Rotation.from_quat(z["body_q"][0,i,3:]).inv()*Rotation.from_matrix(source[0,:3,:3])).magnitude()<1e-5]
        xyz=z["body_q"][:,i,:3]
        np.testing.assert_allclose(np.sqrt(np.mean(np.linalg.norm(xyz-source[:n+1,:3,3],axis=1)**2))*1000,
                                   r["metrics"]["prefix_position_rms_mm"],rtol=1e-6)
    return dict(executed=r["executed"],requested=r["source_intervals"],passed=formal["qualified"],
        stop=r["stop"],metrics=r["metrics"],stage=formal["original"]["stage_metrics"],
        failed_gates=[k for k,v in formal["original"]["heldout_gates"].items() if not v],
        evaluation_s=r["seconds"],repeat_state_error=r["repeat_state_max_error"],result=file_pin(path))


def summarize(d, *, artifact_root=ROOT):
    status=read(d/"batch_status.json")
    assert status["completed"] and not status["unresolved_training_streams"]
    jobs=read(checked(status["ledger"]))
    freeze=read(d/"freeze.json")
    plan=read(checked(freeze["protocol"]))
    for pin in [freeze["local"],freeze["stages"],freeze["quality"],*freeze["models"]]:
        checked(pin)
    historical=read(artifact_root/"runs/wuji_heldout_final_comparison_v1/cost_and_exposure.json")["methods"]["recovery_shared_mf"]
    training_cost=historical["pretraining_card_s"]
    assert training_cost[0]==training_cost[1]
    wm_jobs=read(artifact_root/"runs/phase2_contact6_batch_v1/jobs.json")
    assert len(wm_jobs)==9 and all(j["status"]=="finished" and j["exit_code"]==0 for j in wm_jobs)
    model_cost=sum(j["wall_seconds"] for j in wm_jobs)
    model_fit_subset=sum(j["wall_seconds"] for j in wm_jobs if j["job"] in ("collect_s1","collect_s3","fit"))
    ready_s=0.
    sources={}
    for s in plan["subjects"]:
        target=d/s
        ready_s+=read(target/"input/stage_timing.json")["source_prepare_wall_s"]
        ready_s+=read(target/"input/evaluation_reference.json")["materialize_and_verify_s"]
        source_receipt=read(target/"input/source/source.json")
        with np.load(checked(source_receipt["source_poses"])) as z:
            sources[s]=z["world_from_carton"],z["frames"]
        checked(freeze["subjects"][s]["bundle"])
    common_force=sum(j["wall_s"] for j in jobs if "_force_" in j["job"])
    force_gpu=sum(j["wall_s"] for j in jobs if "_force_cuda" in j["job"])
    # Upper bound includes all host idle time between release and the first formal job.
    common_upper=max(ready_s,datetime.fromisoformat(jobs[0]["started_at"]).timestamp()-(d/"freeze.json").stat().st_mtime)
    output={}
    for arm in plan["arms"]:
        stream="cold_single" if arm=="cold_single" else "shared_actor"
        method="world_model" if arm=="shared_actor_with_local_model" else "actor"
        teacher=0 if stream=="cold_single" else training_cost[0]+historical["teacher_check_or_search_cpu_s"]
        extra=model_cost if method=="world_model" else 0.
        clock=common_force+ready_s+teacher+extra
        card=force_gpu+(training_cost[0] if teacher else 0)
        passed=set()
        rows=[]
        points=[dict(wall_s=clock,passed=0)]
        total_steps=0
        for j in jobs:
            if "_force_" in j["job"]:
                checked(j["receipt"])
                continue
            if "_"+stream+"_" not in j["job"]:
                continue
            if j["status"]!="completed":
                raise ValueError("Investigate and include failed or interrupted cost")
            receipt=checked(j["receipt"])
            s=next(s for s in plan["subjects"] if j["job"].startswith(s+"_"))
            at=int(j["job"].split("_")[-2])
            if j["job"].endswith("_train"):
                t=read(receipt)
                alloc,=read(receipt.parent/"allocated.json")
                assert alloc["worlds"]==plan["worlds"] and alloc["solver_conditioning"]["box_table_geom_solref_ms"]==6
                assert t["learner_steps"]==t["declared_target_steps"]==at and t["role"]=="per_reference_adaptation"
                assert t["per_reference_collected_steps_this_process"]==104640
                total_steps+=t["per_reference_collected_steps_this_process"]
                clock+=j["wall_s"]
                card+=j["wall_s"]
                continue
            directory=receipt.parent
            binding=read(d/(j["job"]+"_binding.json"))
            pin=read(directory/"inputs.json")["actor"]
            checkpoint=checked(pin)
            assert pin["sha256"]==binding["actor_sha256"]
            if at==0:
                assert pin["sha256"]==plan["shared_actor_sha256"]
            else:
                assert checkpoint.name==f"policy_{at}.safetensors" and s+"_"+stream in str(checkpoint)
            truth,frames=sources[s]
            item=audit_result(directory/(method+"_result.json"),binding,truth,frames,truth[0,:3,3],d/s/"stages/contract.json")
            # Each standalone deployment pays startup and overhead once; subtract only
            # measured time spent scoring its companion arm in the co-scheduled process.
            other_s=sum(read(p)["seconds"] for p in directory.glob("*_result.json") if p.name!=method+"_result.json")
            assert j["wall_s"]>=other_s+item["evaluation_s"]-.01
            clock+=j["wall_s"]-other_s
            if item["passed"]:
                passed.add(s)
            points.append(dict(wall_s=clock,passed=len(passed),source=s,steps=at))
            rows.append(dict(subject=s,endpoint=at,**item))
        expected={(s,at) for s in plan["subjects"] for at in plan["budgets"] if at or stream!="cold_single"}
        assert {(x["subject"],x["endpoint"]) for x in rows}==expected and len(rows)==len(expected)
        assert total_steps==len(plan["subjects"])*plan["budgets"][-1]
        output[arm]=dict(endpoint_scores=rows,unique_qualified=len(passed),charged_target_steps=total_steps,
            cumulative_points=points,pretraining_wall_s=teacher,model_acquisition_fit_validation_s=extra,
            target_wall_s=clock-teacher-extra,target_gpu_s=card-(training_cost[0] if teacher else 0),gpu_s=card,
            allocated_wall_bounds_s=[clock,clock+common_upper-ready_s],
            gpu_hours_per_success=card/3600/len(passed) if passed else None)
    return dict(protocol=freeze["protocol"],ledger=file_pin(d/"jobs.json"),arms=output,
        common_target_preparation_bounds_s=[ready_s,common_upper],common_force_wall_s=common_force,
        local_model_fit_and_training_source_collection_s=model_fit_subset,
        full_contact6_model_study_s=model_cost,actual_unique_formal_jobs=len(jobs),
        actual_unique_target_wall_s=sum(j["wall_s"] for j in jobs),
        actual_batch_elapsed_s=(datetime.fromisoformat(jobs[-1]["ended_at"])-datetime.fromisoformat(jobs[0]["started_at"])).total_seconds(),
        actual_unique_target_gpu_s=sum(j["wall_s"] for j in jobs if j["gpu"]),
        unique_adaptation_steps=sum(x["charged_target_steps"] for k,x in output.items() if k!="shared_actor_with_local_model"),
        actual_failing_endpoints=sum(not x["passed"] for a in output.values() for x in a["endpoint_scores"]),
        cost_scope="Budget starts with source bundles and development seed trajectories available. Charge original shared policy pretraining including unsuccessful endpoints, entire contact6 CPU acquisition/fit/validation batch for the model arm, target preparation, force certificates, training and verification. Upper bound for release-to-setup includes intervening idle/development time. Historical manual development and failed 20 ms pilot are research costs outside this standalone recipe. Per-arm target work is allocated as serial standalone deployment; unique study totals count shared work once.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--artifact-root",type=Path,default=ROOT,
                   help="Checkout or archive containing the frozen historical runs")
    a=p.parse_args()
    write_json(a.output,summarize(a.study.resolve(),artifact_root=a.artifact_root.resolve()))

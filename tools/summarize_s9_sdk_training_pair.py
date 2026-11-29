"""Audit initialization, sampling, verified grasp, whole-clip qualification and matched cost."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from safetensors import safe_open

from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.strict_json import write_json


def read(p):
    return json.loads(p.read_bytes())


def summarize(study):
    complete=read(study/"completed.json")
    jobs=read(verify_file_pin(complete["jobs"]))
    by_name={r["job"]:r for r in jobs if r["status"]=="completed"}
    plan=read(verify_file_pin(complete["plan"]))
    canonical=read(verify_file_pin(plan["canonical"]).parent/"initial.json")
    zero=verify_file_pin(plan["canonical"]).with_name("policy_0.safetensors")
    with safe_open(str(zero),framework="numpy") as saved,safe_open(str(study/"cold_zero.safetensors"),framework="numpy") as tagged:
        assert saved.keys()==tagged.keys()
        for k in saved.keys():
            np.testing.assert_array_equal(saved.get_tensor(k),tagged.get_tensor(k))
    reference=verify_file_pin(plan["reference"])
    with np.load(reference.with_name("reference_inputs.npz")) as ref:
        obj=ref["object_body_position"][:,0,:]
        frames=ref["frames"]
    stage=verify_file_pin(plan["evaluation_stage"])
    with np.load(stage.with_name("source_intervals.npz")) as st:
        np.testing.assert_array_equal(frames,st["source_frame_ids"])
        air=st["airborne_intervals"]
    rows=[]
    cost={}
    physics=[]
    source_lift=1000*(obj[:,2]-obj[0,2])
    for arm in ("cold","warm"):
        training=by_name[arm+"_train"]
        receipt=verify_file_pin(training["receipt"])
        train=read(receipt)
        init=read(receipt.parent/"shared_initial_loader.json")
        assert init["full_training_tree_sha256"]==canonical["full_training_tree_sha256"]
        assert train["learner_steps"]==train["per_reference_collected_steps_this_process"]==plan["endpoint_steps"][-1]
        alloc,=read(receipt.parent/"allocated.json")
        assert alloc["worlds"]==192 and alloc["solver_conditioning"]["box_table_geom_solref_ms"]==6 and alloc["sha256"]==plan["reference"]["sha256"]
        env=read(receipt.parent/"environment.json")
        physics.append({k:env[k] for k in ("training","scene","env","reset","curriculum","action","objective")})
        if arm=="warm":
            transfer=read(receipt.parent/"adaptation_start.json")
            assert transfer["source_sha256"]==plan["teacher"]["sha256"] and transfer["target_replay_size"]==transfer["target_native_steps"]==0
        else:
            assert not (receipt.parent/"adaptation_start.json").exists()
        start=datetime.fromisoformat(training["started_at"]).timestamp()
        failed_train_s=sum(r["wall_s"] for r in jobs if r["job"]==arm+"_train" and r["status"]=="failed")
        spent_eval=0.
        first_grasp=None
        first_full=None
        for budget in plan["endpoint_steps"]:
            tag=f"{arm}_{budget}_eval"
            if tag not in by_name:
                bad=read(study/(tag+"_nonfinite.json"))
                assert not bad["health"]["usable"]
                rows.append(dict(arm=arm,steps=budget,qualified=False,grasp=False,unusable=True))
                continue
            job=by_name[tag]
            score=verify_file_pin(job["receipt"])
            actual=read(score)
            actor=verify_file_pin(read(score.parent/"inputs.json")["actor"])
            if budget:
                assert actor==(receipt.parent/"checkpoints"/f"policy_{budget}.safetensors")
            else:
                assert actor==(study/"cold_zero.safetensors" if arm=="cold" else Path(plan["teacher"]["path"]))
            with np.load(score.with_name("actor.npz")) as z:
                n=len(z["body_q"])-1
                assert n==actual["executed"] and n+1<=len(frames)
                oid,=np.where(np.linalg.norm(z["body_q"][0,:,:3]-obj[0],axis=1)<2e-6)[0]
                lift=1000*(z["body_q"][1:,oid,2]-obj[0,2])
                c=z["substep_contacts"].reshape(n,40,6)
                loads=c[:,:,:2].mean(1)/(.15*9.81)
                supported=air[:n] & (loads[:,0]>=.1) & (loads[:,1]<.05)
                qualifying=supported & (lift>=source_lift.max()*.5)
                edges=np.diff(np.r_[False,qualifying,False].astype(int))
                begins=np.flatnonzero(edges==1); durations=np.flatnonzero(edges==-1)-begins
                streak=int(max(durations,default=0))
                eligible=begins[durations>=6]
                contacts=z["contact_rows"]
                first,second=contacts[:,0],contacts[:,1]
                sign=np.isin(first,z["object_shape_ids"]).astype(float)-np.isin(second,z["object_shape_ids"])
                hand=np.isin(first,z["hand_shape_ids"])|np.isin(second,z["hand_shape_ids"])
                impulses=np.r_[0.,np.cumsum(contacts[:,8]*sign*hand)]
                hand_vertical=np.diff(impulses[z["contact_offsets"][::40]])/40
                assert len(hand_vertical)==n
                robust=qualifying&(hand_vertical>=.7*.15*9.81)
                edges=np.diff(np.r_[False,robust,False].astype(int))
                vertical_streak=int(max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0))
                assert np.isfinite(c).all() and len(z["command_joint_f"])==40*n
            verdict=actual["formal"]
            assert actual["repeat_state_max_error"]==0 and verdict["repeats"][0]["source_intervals"]==n
            elapsed=failed_train_s+(max(0.,actor.stat().st_mtime-start) if budget else 0.)
            spent_eval+=sum(r["wall_s"] for r in jobs if r["job"]==tag)
            detail=dict(arm=arm,steps=budget,executed=n,requested=len(frames)-1,peak_lift_mm=actual["metrics"]["peak_observed_lift_mm"],
                total_air=int(air.sum()),seen_air=int(air[:n].sum()),supported_air=int(supported.sum()),longest_streak=streak,
                vertical_load_streak=vertical_streak,grasp=bool(streak>=6),first_grasp_source_interval=int(frames[eligible[0]]) if len(eligible) else None,
                complete=verdict["original"]["heldout_gates"]["complete"],release=verdict["original"]["heldout_gates"]["release"],
                qualified=verdict["qualified"],failed_gates=[k for k,v in verdict["original"]["heldout_gates"].items() if not v],
                native_termination=actual["stop"],metrics=actual["metrics"],checkpoint_training_wall_s=elapsed,
                allocated_time_with_ordered_checks_s=elapsed+spent_eval,score_job_end_utc=job["ended_at"],score=file_pin(score))
            rows.append(detail)
            def milestone():
                return dict(steps=budget,checkpoint_training_s=elapsed,allocated_with_checks_s=elapsed+spent_eval,
                            actually_verified_utc=job["ended_at"])
            if detail["grasp"] and first_grasp is None:first_grasp=milestone()
            if detail["qualified"] and first_full is None:first_full=milestone()
        cost[arm]=dict(training_gpu_occupied_s=training["wall_s"]+failed_train_s,eval_s=spent_eval,first_grasp=first_grasp,
            first_strict=first_full,updates=train["optimizer_updates"],first_training_metrics=init["comparison_to_fresh"])
    # Logger destinations and any bookkeeping paths do not change the training algorithm.
    assert physics[0]==physics[1], "Different training or physics settings"
    teacher_cost=read(Path(__file__).resolve().parents[1]/"runs/wuji_heldout_final_comparison_v1/cost_and_exposure.json")["methods"]["recovery_shared_mf"]
    write_json(study/"comparison.json",dict(plan=complete["plan"],rows=rows,cost=cost,
        original_shared_pretraining_gpu_s=teacher_cost["pretraining_card_s"],
        timing="Elapsed to published checkpoint includes compilation and earlier checkpoint writes; ordered-check allocation adds measured costs for that arm's checkpoints through that budget. Scores were measured after each arm finished training. Source preparation and previous shared training are separate."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    summarize(p.parse_args().study.resolve())

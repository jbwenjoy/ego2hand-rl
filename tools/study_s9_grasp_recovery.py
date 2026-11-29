"""Switch feedback controllers on an undisturbed shared-policy trajectory in S9."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import warp as wp

from collect_phase2_contact_branches import contact_variant
from evaluate_flash_wuji_quality import score,source_truth
from evaluate_wuji_heldout import one
from flash_chord.configuration import instantiate_typed
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.environment import WarpRLEnv
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference
from probe_flash_wuji_replay import rebuilt
from run_phase2_online_development import step
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.ego.source_stage_contract import load_frozen_stages
from supermimic_research.ego.recovery_switch import RecoverySwitch,previous_vertical_load
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.runtime.flash_quality import SolverRecorder,STATES,repeat_control_trajectory
from supermimic_research.strict_json import write_json


def read(p):
    return json.loads(p.read_bytes())


def main(cfgpath,out,blend_at=(),blend_frames=4,window_at=12,durations=(),rule_path=None):
    wp.set_device("cpu")
    cfg=read(cfgpath)
    parent=Path(cfg["parent"]).resolve()
    subject=parent/cfg["subject"]
    parquet,=(subject/"input").rglob("data.parquet")
    export=read(parquet.with_name("export.json"))
    truth,human,frames=source_truth(parquet)
    source_actor,rescue_actor=[verify_file_pin(read(parent/cfg[k]/"inputs.json")["actor"]) for k in ("prefix","rescue")]
    def checkpoint(path):
        meta=read_checkpoint_metadata(path)
        return instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig),meta
    tc,meta=checkpoint(source_actor)
    def factory():
        env=rebuilt(parquet,source_actor,True)
        contact_variant(env,6)
        WarpRLEnv(env).set_curriculum(replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.))
        env.reset(frame_id=0)
        if env.config.auto_reset or env.config.voc.max_force or env.config.voc.max_torque:
            raise ValueError("Expected unassisted frame-zero evaluation")
        return env
    actors=[load_policy_for_inference(str(p),checkpoint(p)[0],jnp.zeros((1,276)),26,deterministic=True,device=jax.devices("cpu")[0]) for p in (source_actor,rescue_actor)]
    historical=[]
    for k in ("prefix","rescue"):
        with np.load(parent/cfg[k]/"actor.npz") as z:
            historical.append({n:z[n] for n in (*STATES,"actor_residual_executed","substep_contacts")})
    contract=subject/"stages/contract.json"
    masks,stage=load_frozen_stages(contract,contract_sha256=file_pin(contract)["sha256"],
        raw_source_report_sha256=export["raw_source"]["sha256"],frames=frames,truth=truth)
    scoring=read(Path("configs/hocap_carton_evaluation.json"))
    extent=scan_extents_m(parquet)
    if rule_path:
        rule=read(rule_path)
        with np.load(parquet.with_name("reference_inputs.npz")) as z:
            ref_wrist=z["robot_root_position"]
            ref_distance=z["tip_to_scan_m"].min(axis=1)
        mapping=read(Path("runs/hocap_subject1_learned_native_visual_v1/body_mapping.json"))
        palm=mapping["body_labels"].index("right_palm_link")
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"inputs.json",dict(config=file_pin(cfgpath),tool=file_pin(__file__),blend_at=list(blend_at),blend_frames=blend_frames,actors=[file_pin(p) for p in (source_actor,rescue_actor)],
        references=[file_pin(parent/cfg[k]/"actor.npz") for k in ("prefix","rescue")],parquet=file_pin(parquet),contract=file_pin(contract)))
    def evaluate(at,mode,duration=None):
        env=factory()
        rec=SolverRecorder(env)
        mass=float(env.model.body_mass.numpy()[rec.obj_id])
        stop=dict(failed=False,truncated=False,termination_causes=[],reason="source final sample")
        actions=[]
        switch=RecoverySwitch(rule,mode) if rule_path and mode in rule["exit_modes"] else None
        signals=[]
        for i in range(len(frames)-1):
            if switch is not None:
                pose=env.state_0.body_q.numpy()
                hand_bw,table_bw=previous_vertical_load(rec,40,mass*9.81)
                signals.append(dict(tip_distance=float(ref_distance[i]),relative_wrist_error=float(np.linalg.norm(
                    (pose[palm,:3]-pose[rec.obj_id,:3])-(ref_wrist[i]-truth[i,:3,3]))),
                    lift=float(pose[rec.obj_id,2]-truth[0,2,3]),hand_bw=hand_bw,table_bw=table_bw))
                rescue=switch.update(i,**signals[-1])
                at=switch.start if switch.start is not None else i
            if i<=at or mode=="never":
                for k in STATES:
                    np.testing.assert_array_equal(getattr(env.state_0,k).numpy(),historical[0][k][i])
            obs=jnp.asarray(np.r_[env.observation.numpy().ravel(),extent][None])
            def action(index):
                actor,fn,key,_=actors[index]
                v,_=fn(actor,obs,key)
                return np.asarray(v).ravel().copy()
            if switch is not None:
                cmd=action(1 if rescue else 0)
                if switch.start is None:
                    np.testing.assert_array_equal(cmd,historical[0]["actor_residual_executed"][i])
            elif i<at or mode=="never":
                cmd=action(0)
                np.testing.assert_array_equal(cmd,historical[0]["actor_residual_executed"][i])
            elif mode=="full":
                cmd=action(1)
            elif mode=="window":
                cmd=action(1 if i<at+duration else 0)
            elif mode=="blend":
                # Smooth the change in action, with both actors reading the
                # actual branch state throughout the transition.
                u=min(1.,(i-at+1)/blend_frames)
                weight=u*u*(3.-2.*u)
                cmd=action(1) if u==1. else (1.-weight)*action(0)+weight*action(1)
            else:
                cmd=action(0); cold=action(1)
                block=slice(0,6) if mode=="wrist" else slice(6,26)
                cmd[block]=cold[block]
            actions.append(cmd)
            ended=step(env,cmd,i)
            rec.end_frame()
            if ended:
                stop=dict(failed=bool(env.done.numpy()[0]) or i+1<len(frames)-1,truncated=bool(env.truncation.numpy()[0]),
                          termination_causes=[k for k,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]],
                          reason="native episode ended")
                break
        rec.close()
        tr=rec.materialize()
        n=len(actions)
        assert n>=min(at,len(historical[0]["body_q"])-1)
        np.testing.assert_array_equal(tr["substep_contacts"][:min(n,at)*40],historical[0]["substep_contacts"][:min(n,at)*40])
        if at==0 and mode=="full" or mode=="never":
            ref=historical[int(mode=="full")]
            for k in (*STATES,"substep_contacts"):
                np.testing.assert_array_equal(tr[k],ref[k])
        _,_,again,_=repeat_control_trajectory(factory,tr,stop,len(frames))
        for k in (*STATES,"substep_contacts"):
            np.testing.assert_array_equal(tr[k],again[k])
        met,_,gates=score(tr,truth,human,frames,env,rec,scoring,export["sequence"],stop,0.)
        physical=one(tr,gates,stop,masks,stage,stage["config"],rec.obj_id,mass,40)
        loads=tr["substep_contacts"].reshape(n,40,6).mean(axis=1)
        lift=1000*(tr["body_q"][1:,rec.obj_id,2]-truth[0,2,3])
        st=stage["config"]
        mask=masks["airborne_intervals"][:n] & (loads[:,0]>=mass*9.81*st["minimum_normal_load_bodyweights"]) & (loads[:,1]<mass*9.81*st["maximum_airborne_table_load_bodyweights"])
        cutoff=at+duration if mode=="window" else at
        if switch is not None:
            cutoff=switch.end if switch.end is not None else n
        recovery=mask & (lift>=cfg["minimum_source_peak_lift_fraction"]*met["peak_source_lift_mm"]) & (np.arange(n)>=cutoff)
        edges=np.diff(np.r_[False,recovery,False].astype(int))
        streak=max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0)
        label=f"{at:03d}_{mode}" if duration is None else f"{at:03d}_window_{duration:03d}"
        np.savez_compressed(out/(label+".npz"),**tr,actor_residual_executed=np.stack(actions))
        row=dict(at=at,source_frame=int(frames[0])+at,mode=mode,executed=n,longest_recovery_streak=int(streak),
            lift_recovered=bool(streak>=cfg["minimum_consecutive_air_intervals"]),supported_air=int(mask.sum()),
            registered_air=int(masks["airborne_intervals"].sum()),metrics=met,stop=stop,physical=physical,exact_repeat=True)
        if duration is not None:
            row.update(rescue_cycles=duration,handback=at+duration,
                       shared_cycles_after_return=max(0,n-cutoff),supported_air_after_return=int(mask[cutoff:].sum()))
            if cfg["prefix"]=="subject_9_shared_actor_418560_eval_a1":
                with np.load(Path("runs/s9_grasp_recovery_v1")/f"{at:03d}_full.npz") as full:
                    for k in STATES:
                        np.testing.assert_array_equal(tr[k][:cutoff+1],full[k][:min(cutoff,n)+1])
                    np.testing.assert_array_equal(np.stack(actions)[:cutoff],full["actor_residual_executed"][:min(cutoff,n)])
        if switch is not None:
            row.update(start=switch.start,end=switch.end,shared_cycles_after_return=n-cutoff,
                rescue_cycles=0 if switch.start is None else cutoff-switch.start,
                supported_air_after_return=int(mask[cutoff:].sum()),signals=signals)
        write_json(out/(label+".json"),row)
        print(label,n,round(met["peak_observed_lift_mm"],1),int(mask.sum()),int(streak),flush=True)
        return row
    if rule_path:
        write_json(out/"rule_binding.json",dict(rule=file_pin(rule_path),logic=file_pin(Path(__file__).resolve().parents[1]/"src/supermimic_research/ego/recovery_switch.py")))
        rows=[evaluate(0,mode) for mode in rule["exit_modes"]]
        rows.append(evaluate(rule["fixed_at"],"window",rule["fixed_duration"]))
        rows.append(evaluate(0,"never"))
        write_json(out/"rule_results.json",dict(rows=rows))
        return
    if durations:
        if blend_at or min(durations)<1 or max(durations)+window_at>=len(frames)-1:
            raise ValueError("Invalid finite rescue window")
        write_json(out/"window_plan.json",dict(at=window_at,durations=list(durations),
            matched_full=file_pin(Path("runs/s9_grasp_recovery_v1")/f"{window_at:03d}_full.npz"),
            lift_test="Six consecutive qualified source-air intervals AFTER handback; original strict and release scores separate."))
        write_json(out/"window_results.json",dict(rows=[evaluate(window_at,"window",k) for k in durations]))
        return
    if blend_at:
        if blend_frames<1 or any(t<0 or t>=len(historical[0]["actor_residual_executed"]) for t in blend_at):
            raise ValueError("Blend requires a valid prefix and positive duration")
        write_json(out/"blend_results.json",dict(rows=[evaluate(at,"blend") for at in blend_at]))
        return
    baseline=evaluate(0,"never")
    coarse=cfg["switch_intervals"]
    rows={at:evaluate(at,"full") for at in coarse}
    for lo,hi in zip(coarse,coarse[1:]):
        if rows[lo]["lift_recovered"]!=rows[hi]["lift_recovered"]:
            for at in range(lo+1,hi):
                rows[at]=evaluate(at,"full")
    positive=[at for at,r in rows.items() if at>0 and r["lift_recovered"]]
    partials=[]
    if positive:
        at=max(positive)
        partials=[evaluate(at,mode) for mode in ("wrist","fingers")]
    write_json(out/"results.json",dict(baseline=baseline,by_switch=[rows[k] for k in sorted(rows)],partials=partials))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/hocap_s9_grasp_recovery.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--blend-at",nargs="+",type=int,default=[])
    p.add_argument("--blend-frames",type=int,default=4)
    p.add_argument("--window-at",type=int,default=12)
    p.add_argument("--durations",nargs="+",type=int,default=[])
    p.add_argument("--rule",type=Path)
    a=p.parse_args()
    main(a.config,a.out,a.blend_at,a.blend_frames,a.window_at,a.durations,a.rule)

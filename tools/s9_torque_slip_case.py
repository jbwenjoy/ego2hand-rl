"""Matched-prefix torque-policy crossover with per-digit slip and independent command replay."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import newton
import numpy as np
from omegaconf import OmegaConf
import warp as wp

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
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.runtime.flash_quality import COMMANDS,STATES,repeat_control_trajectory
from supermimic_research.strict_json import write_json
from train_s9_receiver import SlipRecorder

PLAN=Path("configs/s9_torque_slip_recovery.json")


def read(p):
    return json.loads(p.read_bytes())


def run(a):
    start=monotonic()
    wp.set_device("cpu")
    plan=read(PLAN)
    parent=Path(plan["study"])
    inputs={k:read(parent/f"torque_{k}_eval_a1/inputs.json") for k in plan["checkpoints"]}
    parquet=verify_file_pin(inputs[a.first]["reference"])
    paths={k:verify_file_pin(v["actor"]) for k,v in inputs.items()}
    assert len({v["reference"]["sha256"] for v in inputs.values()})==1
    binding=read(parent/f"torque_{a.first}_eval_binding.json")
    stage_path=Path(binding["stage_path"])
    truth,human,frames=source_truth(parquet)
    masks,contract=load_frozen_stages(stage_path,contract_sha256=binding["stage_sha256"],
            raw_source_report_sha256=read(parquet.with_name("export.json"))["raw_source"]["sha256"],frames=frames,truth=truth)
    meta=read_checkpoint_metadata(paths[a.first])
    tc=instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig)
    stage=replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.)
    delta=np.array([*a.offset,0.])/1000
    def factory():
        env=rebuilt(parquet,paths[a.first],True,sim_profile=plan["physics"])
        WarpRLEnv(env).set_curriculum(stage)
        env.reset(frame_id=0)
        if delta.any():
            obj=env.scene.objects[0]
            coords=list(obj.root.free_q_ids)[:3]
            q=env.state_0.joint_q.numpy()
            q[coords]+=delta
            env.state_0.joint_q.assign(q)
            newton.eval_fk(env.model,env.state_0.joint_q,env.state_0.joint_qd,env.state_0)
            env.observation_strategy.compute(env.state_0)
            np.testing.assert_allclose(env.state_0.body_q.numpy()[obj.bodies[0].body_id,:3],truth[0,:3,3]+delta,atol=5e-7,rtol=0)
        assert not env.config.auto_reset and not env.config.voc.max_force and not env.config.voc.max_torque
        return env
    env=factory()
    actors={}
    extent=scan_extents_m(parquet)
    channel_sources=getattr(a,"channel_sources",None)
    required={a.first,a.last}
    if channel_sources:
        required.update(channel_sources)
        if not 0<=a.switch<a.window_end<len(frames):
            raise ValueError("Invalid channel intervention window")
    for k in sorted(required):
        actors[k]=load_policy_for_inference(str(paths[k]),tc,jnp.zeros((1,170)),26,deterministic=True,device=jax.devices("cpu")[0])[:3]
    assert env.observation_dim+len(extent)==170
    rec=SlipRecorder(env,group_by_finger=True)
    stop=dict(failed=False,truncated=False,reason="source final sample",termination_causes=[])
    observations,actions=[],[]
    for i in range(len(frames)-1):
        obs=np.r_[env.observation.numpy().ravel(),extent]
        observations.append(obs)
        k=a.first if a.first==a.last or i<a.switch else a.last
        sources=channel_sources if channel_sources and a.switch<=i<a.window_end else (k,k,k)
        predictions={}
        for policy in sorted(set(sources)):
            actor,act,key=actors[policy]
            action,key=act(actor,jnp.asarray(obs[None]),key)
            actors[policy]=(actor,act,key)
            predictions[policy]=np.asarray(action).ravel()
        actions.append(np.concatenate([predictions[sources[0]][:3],predictions[sources[1]][3:6],
                                       predictions[sources[2]][6:]]))
        ended=step(env,actions[-1],i)
        rec.end_frame()
        if ended:
            stop=dict(failed=bool(env.done.numpy()[0]) or i<len(frames)-2,truncated=bool(env.truncation.numpy()[0]),
                      reason="native episode ended",termination_causes=[n for n,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]])
            break
    rec.close()
    tr=rec.materialize()
    n=len(actions)
    grouped=np.asarray(rec.grouped_slip).reshape(n,40,6,2).sum(axis=1)
    slip=np.asarray(rec.slip).reshape(n,40,2).sum(axis=1)
    # The original total rounds each substep's summed float32 normal impulse;
    # bincount groups those same positive contact terms in float64.
    np.testing.assert_allclose(grouped.sum(axis=1),slip,atol=1e-12,rtol=8*np.finfo(np.float32).eps)
    for _ in range(2):
        _,_,rep,end=repeat_control_trajectory(factory,tr,stop,len(frames))
        for field in (*STATES,"substep_contacts"):
            np.testing.assert_array_equal(rep[field],tr[field])
        assert end["failed"]==stop["failed"] and end["truncated"]==stop["truncated"]
    if not delta.any():
        original=parent/f"torque_{a.first}_eval_a1/actor.npz"
        count=n if a.first==a.last and not channel_sources else min(a.switch,n)
        with np.load(original) as saved:
            for field in STATES:
                np.testing.assert_array_equal(saved[field][:count+1],tr[field][:count+1])
            for field in COMMANDS:
                np.testing.assert_array_equal(saved["command_"+field][:count*40],tr["command_"+field][:count*40])
            np.testing.assert_array_equal(saved["slip_impulse_and_weighted_speed2"][:count],slip[:count])
            np.testing.assert_array_equal(saved["actor_residual_executed"][:count],actions[:count])
    m,_,g=score(tr,truth,human,frames,env,rec,read(Path("configs/hocap_carton_evaluation.json")),"subject9_G07_2",stop,0.)
    phy=one(tr,g,stop,masks,contract,{},rec.obj_id,float(env.model.body_mass.numpy()[rec.obj_id]),40)
    air=masks["airborne_intervals"][:n]
    loads=tr["substep_contacts"].reshape(n,40,6).mean(axis=1)[:,:2]/(.15*9.81)
    support=(loads[:,0]>=.1)&(loads[:,1]<.05)
    imp,weighted=slip[air].sum(axis=0)
    # Height threshold is relative to the original source; xy perturbations leave initial height fixed.
    lift=tr["body_q"][1:,rec.obj_id,2]-truth[0,2,3]
    half=(truth[:,2,3].max()-truth[0,2,3])/2
    edges=np.diff(np.r_[False,air&support&(lift>=half),False].astype(int))
    streak=int(max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0))
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/"actor.npz",**tr,actor_residual_executed=np.stack(actions),observations=np.stack(observations),
                        slip_impulse_and_weighted_speed2=slip,grouped_slip=grouped,source_air=air,supported=support)
    write_json(a.out/"result.json",dict(first=a.first,last=a.last,switch=a.switch,offset_mm=a.offset,
               channel_sources=channel_sources,window_end=getattr(a,"window_end",None),
               plan=file_pin(PLAN),script=file_pin(__file__),actors={str(k):file_pin(p) for k,p in paths.items()},
               reference=file_pin(parquet),executed=n,requested=len(frames)-1,stop=stop,metrics=m,
               gates=phy["heldout_gates"],strict=bool(phy["numerical_pass"] and binding["force_validated"]),
               grasp=streak>=6,streak=streak,release=phy["heldout_gates"]["release"],
               air_supported=int((air&support).sum()),source_air=int(masks["airborne_intervals"].sum()),
               air_slip_mm_s=float(1000*np.sqrt(weighted/imp)) if imp else None,
               air_impulse_Ns=float(imp),air_finger_sums=grouped[air].sum(axis=0).tolist(),
               independent_replays=2,seconds=monotonic()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    for name in ("first","last","switch"):
        p.add_argument("--"+name,type=int,required=True)
    p.add_argument("--offset",type=int,nargs=2,required=True)
    p.add_argument("--channel-sources",type=int,nargs=3)
    p.add_argument("--window-end",type=int)
    run(p.parse_args())

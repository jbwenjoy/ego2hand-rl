"""Matched actor, model-selected and native-selected local corrections from the source start."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import warp as wp

from collect_phase2_contact_branches import contact_variant
from evaluate_flash_wuji_quality import resolved_pin, score, source_truth
from flash_chord.configuration import instantiate_typed
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.environment import WarpRLEnv
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference
from phase2_rollout_model import rollout
from probe_flash_wuji_replay import rebuilt
from supermimic_research.artifacts import file_pin
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.runtime.flash_quality import SolverRecorder, repeat_control_trajectory, STATES, world_tips
from supermimic_research.strict_json import write_json


def corner_error(pose, truth, corners):
    rotation=Rotation.from_quat(pose[...,3:].reshape(-1,4),scalar_first=True).as_matrix().reshape(*pose.shape[:-1],3,3)
    actual=corners @ rotation.swapaxes(-1,-2)+pose[...,:3,None].swapaxes(-1,-2)
    target=corners @ truth[:,:3,:3].transpose(0,2,1)+truth[:,None,:3,3]
    return np.square(actual-target).sum(-1).mean((-2,-1))*1e6


def step(env, action, frame):
    if int(env.timestep.numpy()[0])!=frame or np.any(env.object_control_scale.numpy()) or not np.isfinite(action).all():
        raise ValueError("Invalid source clock, assistance or control")
    env.step(wp.array(np.asarray(action,np.float32).reshape(env.action_input.shape),dtype=wp.float32,device=env.device))
    return bool(env.done.numpy()[0] or env.truncation.numpy()[0])


def model_choices(models,env,action_paths,reference,extent,frame,corners,truth):
    obs=env.observation.numpy().ravel()
    env._compute_critic_context(env.state_0,env.critic_context)
    ctx=env.critic_context.numpy().ravel()
    x=np.r_[obs[:60],obs[94:273],ctx[4:10]].astype("f4")
    h=action_paths.shape[1]
    inputs=np.array([np.r_[reference[frame+i+1],extent,ctx[:3],(frame+i)/(len(reference)-1)]
                     for i in range(h)],dtype="f4")
    costs,early=[],[]
    for model in models:
        poses,stops=rollout(model,x,action_paths,inputs)
        costs.append(corner_error(poses,truth,corners))
        early.append((stops>=0).any(1))
    return np.mean(early,axis=0)>.5,np.mean(costs,axis=0)


def native_choices(factory,current,prefix,paths,frame,corners,truth,counter):
    snapshot={k:getattr(current.state_0,k).numpy().copy() for k in STATES}
    warm=current.solver.mjw_data.qacc_warmstart.numpy().copy()
    costs,failed=[],[]
    for path in paths:
        env=factory()
        recorder=SolverRecorder(env)
        try:
            for j,action in enumerate(prefix):
                if step(env,action,j):
                    raise ValueError("Reconstructed prefix terminated prematurely")
            counter["prefix"]+=len(prefix)
            for k in STATES:
                np.testing.assert_array_equal(getattr(env.state_0,k).numpy(),snapshot[k],err_msg=k)
            np.testing.assert_array_equal(env.solver.mjw_data.qacc_warmstart.numpy(),warm)
            np.testing.assert_array_equal(env.observation.numpy(),current.observation.numpy())
            poses=[]
            ended=False
            for j,action in enumerate(path):
                ended=step(env,action,frame+j)
                v=env.state_0.body_q.numpy()[recorder.obj_id]
                poses.append(np.r_[v[:3],v[6],v[3:6]])
                if ended:
                    break
            counter["candidates"]+=len(poses)
            failed.append(bool(env.done.numpy()[0]) or (ended and frame+len(poses)<counter["length"]))
            costs.append(float(corner_error(np.array(poses)[None],truth[:len(poses)],corners)[0]))
        finally:
            recorder.close()
    return np.array(failed),np.array(costs)


def main(args):
    wp.set_device("cpu")
    cfg=json.loads(args.config.read_bytes())
    formal=json.loads(args.formal_binding.read_bytes()) if args.formal_binding else None
    if formal:
        cfg=dict(cfg,actor_sha256=formal["actor_sha256"],sequence=formal["sequence"],methods=formal["methods"])
    if file_pin(args.checkpoint)["sha256"]!=cfg["actor_sha256"]:
        raise ValueError("Wrong shared actor")
    export=json.loads(args.parquet.with_name("export.json").read_bytes())
    if export["sequence"]!=cfg["sequence"]:
        raise ValueError("Unexpected development reference")
    truth,human,frames=source_truth(args.parquet)
    sdk_tips=None
    if cfg.get("report_sdk_tip_tracking"):
        if export.get("finger_retargeter")!="wuji_sdk":
            raise ValueError("SDK reference required for hand tracking diagnostics")
        ik=json.loads(resolved_pin(export["direct_ik"]).read_bytes())
        with np.load(resolved_pin(ik["trace"])) as data:
            np.testing.assert_array_equal(data["ik_tip_targets"],human)
            sdk_tips=data["ik_tips"]
    if formal:
        from supermimic_research.ego.source_stage_contract import load_frozen_stages
        from evaluate_wuji_heldout import one
        if formal["parquet_sha256"]!=file_pin(args.parquet)["sha256"]:
            raise ValueError("Frozen reference mismatch")
        arrays,stage=load_frozen_stages(Path(formal["stage_path"]),contract_sha256=formal["stage_sha256"],
            raw_source_report_sha256=export["raw_source"]["sha256"],frames=frames,truth=truth)
    with np.load(args.parquet.with_name("reference_inputs.npz")) as a:
        ref=np.column_stack([a["robot_root_position"],a["robot_root_wxyz"],a["robot_joint_positions"],
                            a["object_body_position"][:,0],a["object_body_wxyz"][:,0]])
    np.testing.assert_allclose(ref[:,-7:-4],truth[:,:3,3],atol=3e-7,rtol=0)
    extent=scan_extents_m(args.parquet)
    mesh=next(p for p in args.parquet.parents if p.name=="assets")/"object_assets/hocap"/export["object_id"]/"visual.obj"
    xyz=np.array([s.split()[1:4] for s in mesh.read_text().splitlines() if s.startswith("v ")],float)
    corners=np.array(list(product(*zip(xyz.min(0),xyz.max(0)))))
    meta=read_checkpoint_metadata(args.checkpoint)
    tc=instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig)
    def factory():
        env=rebuilt(args.parquet,args.checkpoint,True,sim_profile=cfg.get("sim_profile"))
        applied = env.solver.wuji_conditioning.get("box_table_geom_solref_ms")
        if applied is None:
            contact_variant(env,cfg["contact_ms"])
        elif applied != cfg["contact_ms"]:
            raise ValueError("Evaluation protocol conflicts with checkpoint contact settings")
        bridge=WarpRLEnv(env)
        bridge.set_curriculum(replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.))
        env.reset(frame_id=0)
        if env.config.auto_reset or env.config.voc.max_force or env.config.voc.max_torque or np.any(env.object_control_scale.numpy()):
            raise ValueError("Invalid evaluation setup")
        return env
    args.out.mkdir(parents=True,exist_ok=False)
    models=[]
    pins=[]
    for seed in (cfg["seeds"] if "world_model" in cfg["methods"] else []):
        path=args.models/f"priv0_w512_seed{seed}.npz"
        with np.load(path) as f:
            models.append(dict(f))
        pins.append(file_pin(path))
    protocol=json.loads(args.protocol.read_bytes())
    write_json(args.out/"inputs.json",dict(protocol=file_pin(args.protocol),plan=file_pin(args.config),
        actor=file_pin(args.checkpoint),models=pins,reference=file_pin(args.parquet),runner=file_pin(__file__)))
    for method in cfg["methods"]:
        start=perf_counter()
        env=factory()
        if cfg.get("measure_contact_slip"):
            from train_s9_receiver import SlipRecorder
            recorder=SlipRecorder(env)
        else:
            recorder=SolverRecorder(env)
        np.testing.assert_allclose(env.state_0.body_q.numpy()[recorder.obj_id,:3],truth[0,:3,3],atol=5e-7,rtol=0)
        actor,act,key,_=load_policy_for_inference(str(args.checkpoint),tc,jnp.zeros((1,env.observation_dim+len(extent))),26,
            deterministic=True,device=jax.devices("cpu")[0])
        actions,decisions=[],[]
        counter=dict(length=len(frames)-1,prefix=0,candidates=0)
        stop=dict(failed=False,truncated=False,termination_causes=[],reason="source final sample")
        for i in range(len(frames)-1):
            obs=np.r_[env.observation.numpy().ravel(),extent]
            output,key=act(actor,jnp.asarray(obs[None]),key)
            control=np.asarray(output,dtype=np.float32).ravel().copy()
            horizon=cfg["horizon"]
            if method!="actor" and i%cfg["decision_period"]==0 and i+horizon<len(frames):
                paths=np.tile(control,(1+len(cfg["axes"])*2,horizon,1))
                for j,(axis,sign) in enumerate(product(cfg["axes"],(-1,1)),1):
                    paths[j,0,axis]+=sign*cfg["pulse"]
                target=truth[i+1:i+horizon+1]
                if method=="native_search":
                    failed,cost=native_choices(factory,env,actions,paths,i,corners,target,counter)
                else:
                    failed,cost=model_choices(models,env,paths,ref,extent,i,corners,target)
                if not np.isfinite(cost).all():
                    raise ValueError("Nonfinite branch score")
                choice=int(np.lexsort((np.arange(len(cost)),cost,failed))[0])
                control=paths[choice,0].copy()
                decisions.append(dict(frame=i,choice=choice,failed=failed.tolist(),cost_mm2=cost.tolist()))
                write_json(args.out/(method+"_decisions.json"),decisions)
            ended=step(env,control,i)
            recorder.end_frame()
            actions.append(control)
            if ended:
                stop=dict(failed=bool(env.done.numpy()[0]) or i+1<len(frames)-1,truncated=bool(env.truncation.numpy()[0]),
                    termination_causes=[n for n,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]],
                    reason="native episode ended")
                break
        recorder.close()
        trace=recorder.materialize()
        if cfg.get("measure_contact_slip"):
            trace["slip_impulse_and_weighted_speed2"]=np.asarray(recorder.slip).reshape(len(actions),env.config.sim.substeps,2).sum(axis=1)
        np.savez_compressed(args.out/(method+".npz"),**trace,actor_residual_executed=np.stack(actions))
        _,rr,tr,st=repeat_control_trajectory(factory,trace,stop,len(frames))
        common=min(len(trace["body_q"]),len(tr["body_q"]))
        error=max(float(np.max(np.abs(trace[k][:common]-tr[k][:common]))) for k in STATES)
        metrics,phases,gates=score(trace,truth,human,frames,env,recorder,protocol,export["sequence"],stop,error)
        if cfg.get("measure_contact_slip"):
            slip=trace["slip_impulse_and_weighted_speed2"]
            groups=[("prefix",slip)]
            if formal:
                groups.append(("source_air",slip[arrays["airborne_intervals"][:len(slip)]]))
            for label,samples in groups:
                impulse,weighted=samples.sum(axis=0)
                metrics[label+"_loaded_slip_rms_mm_s"]=float(1000*np.sqrt(weighted/impulse)) if impulse>0 else None
        if sdk_tips is not None:
            tips=world_tips(trace["body_q"],recorder.hand)
            target=sdk_tips[:len(tips)]
            def tip_rms_mm(delta):
                return float(1000*np.sqrt(np.square(delta).sum(axis=-1).mean()))
            metrics["prefix_actual_to_sdk_fingertip_rms_mm"]=tip_rms_mm(tips-target)
            metrics["prefix_sdk_to_human_fingertip_rms_mm"]=tip_rms_mm(target-human[:len(tips)])
        rm,_,rg=score(tr,truth,human,frames,rr.env,rr,protocol,export["sequence"],st,error)
        formal_result={}
        if formal:
            mass=float(env.model.body_mass.numpy()[recorder.obj_id])
            def adjudicate(t,g,stop_state):
                return one(t,g,stop_state,arrays,stage,{},recorder.obj_id,mass,env.config.sim.substeps)
            base=adjudicate(trace,gates,stop)
            repeats=[adjudicate(tr,rg,st)]
            if base["numerical_pass"]:
                repeat_env,repeat_rec,repeat_trace,repeat_stop=repeat_control_trajectory(factory,trace,stop,len(frames))
                _,_,repeat_gates=score(repeat_trace,truth,human,frames,repeat_env,repeat_rec,protocol,export["sequence"],repeat_stop,0.)
                repeats.append(adjudicate(repeat_trace,repeat_gates,repeat_stop))
                np.savez_compressed(args.out/(method+"_repeat1.npz"),**tr)
                np.savez_compressed(args.out/(method+"_repeat2.npz"),**repeat_trace)
            formal_result=dict(binding=file_pin(args.formal_binding),original=base,repeats=repeats,
                qualified=bool(base["numerical_pass"] and len(repeats)==2 and all(r["numerical_pass"] for r in repeats)
                    and formal["force_validated"]))
        write_json(args.out/(method+"_result.json"),dict(method=method,source_intervals=len(frames)-1,
            executed=len(actions),stop=stop,counter=counter,seconds=perf_counter()-start,metrics=metrics,phases=phases,
            gates=gates,repeat_state_max_error=error,repeat_metrics=rm,repeat_gates=rg,decisions=decisions,
            scope="Frozen target evaluation" if formal else "Development base gates only",formal=formal_result))
        print(method,len(actions),stop["reason"],round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","parquet","protocol","config","models","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--formal-binding",type=Path)
    main(p.parse_args())

"""Fit the existing S9 shared receiver on rescued trajectories and test matched handbacks."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import warp as wp

from collect_phase2_contact_branches import contact_variant
from evaluate_flash_wuji_quality import score,source_truth
from evaluate_wuji_heldout import one
from flash_chord.configuration import instantiate_typed
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.environment import WarpRLEnv
from flash_chord.training.flash_sac.checkpoint import save_actor_checkpoint
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import create_actor_template,load_policy_for_inference
from flash_chord.training.flash_sac.network import deterministic_action,project_unit_parameters
from probe_flash_wuji_replay import rebuilt
from run_phase2_online_development import step
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.ego.source_stage_contract import load_frozen_stages
from supermimic_research.runtime.flash_quality import SolverRecorder,STATES,repeat_control_trajectory
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.strict_json import write_json


def read(p):
    return json.loads(p.read_bytes())


class SlipRecorder(SolverRecorder):
    """Finite-substep slip of the two material points at each loaded hand-box contact."""
    def __init__(self,env,*,group_by_finger=False):
        super().__init__(env)
        self.shape_body=env.model.shape_body.numpy()
        self.slip=[]
        self.grouped_slip=None
        if group_by_finger:
            self.grouped_slip=[]
            self.finger_group=np.full(len(self.shape_body),-1)
            for link in self.hand.link_geometry:
                name=link.link_name
                if "palm" in name:
                    group=0
                else:
                    group,=[i for i in range(1,6) if f"finger{i}_" in name]
                self.finger_group[list(link.shape_ids)]=group

    def step(self,s0,s1,control,contacts,dt):
        super().step(s0,s1,control,contacts,dt)
        n=int(contacts.rigid_contact_count.numpy()[0])
        a=contacts.rigid_contact_shape0.numpy()[:n]
        b=contacts.rigid_contact_shape1.numpy()[:n]
        normal=contacts.rigid_contact_normal.numpy()[:n]
        load=-(normal*contacts.force.numpy()[:n,:3]).sum(1)
        valid=((np.isin(a,self.hand_ids)&np.isin(b,self.object_ids))|
               (np.isin(b,self.hand_ids)&np.isin(a,self.object_ids))) & (load>.01)
        if not valid.any():
            self.slip.append((0.,0.))
            if self.grouped_slip is not None:
                self.grouped_slip.append(np.zeros((6,2)))
            return
        before=s0.body_q.numpy().astype(float)
        after=s1.body_q.numpy().astype(float)
        def displacement(ids,points):
            ix=self.shape_body[ids[valid]]
            q0,q1=before[ix],after[ix]
            pt=points.numpy()[:n][valid]
            return q1[:,:3]-q0[:,:3]+Rotation.from_quat(q1[:,3:]).apply(pt)-Rotation.from_quat(q0[:,3:]).apply(pt)
        rel=(displacement(a,contacts.rigid_contact_point0)-displacement(b,contacts.rigid_contact_point1))/dt
        normal=normal[valid]
        tangent=rel-(rel*normal).sum(1)[:,None]*normal
        impulse=load[valid]*dt
        self.slip.append((impulse.sum(),impulse@np.square(tangent).sum(1)))
        if self.grouped_slip is not None:
            ids=np.where(np.isin(a[valid],self.hand_ids),a[valid],b[valid])
            groups=self.finger_group[ids]
            self.grouped_slip.append(np.column_stack((np.bincount(groups,weights=impulse,minlength=6),
                np.bincount(groups,weights=impulse*np.square(tangent).sum(1),minlength=6))))


def main(cfgpath,out):
    wp.set_device("cpu")
    cfg=read(cfgpath)
    parent=Path("runs/phase2_final_comparison_v1/subject_9")
    study=Path("runs/s9_grasp_recovery_v1")
    prefix=verify_file_pin(read(study/"inputs.json")["actors"][0])
    parquet,=(parent/"input").rglob("data.parquet")
    truth,human,frames=source_truth(parquet)
    masks,stages=load_frozen_stages(parent/"stages/contract.json",
        contract_sha256=file_pin(parent/"stages/contract.json")["sha256"],
        raw_source_report_sha256=read(parquet.with_name("export.json"))["raw_source"]["sha256"],frames=frames,truth=truth)
    protocol=read(Path("configs/hocap_carton_evaluation.json"))
    meta=read_checkpoint_metadata(prefix)
    training=instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig)
    device=jax.devices("cpu")[0]
    original,act,key,_=load_policy_for_inference(str(prefix),training,jnp.zeros((1,276)),26,deterministic=True,device=device)
    net,_=create_actor_template(training,276,26,device=device)
    extent=scan_extents_m(parquet)
    def env_factory():
        env=rebuilt(parquet,prefix,True)
        contact_variant(env,6)
        WarpRLEnv(env).set_curriculum(replace(training.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.))
        env.reset(frame_id=0)
        assert not env.config.auto_reset and not env.config.voc.max_force and not env.config.voc.max_torque
        return env
    def observation(env):
        return np.r_[env.observation.numpy().ravel(),extent].astype(np.float32)
    def sample_path(t):
        return study/f"{t:03d}_full.npz"
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"plan.json",dict(config=file_pin(cfgpath),tool=file_pin(__file__),initial=file_pin(prefix),
        training=[file_pin(sample_path(i)) for i in cfg["training_switches"]],test=file_pin(sample_path(cfg["test_switch"]))))
    examples=[];targets=[]
    for t in cfg["training_switches"]:
        with np.load(sample_path(t)) as tr:
            env=env_factory()
            rec=SolverRecorder(env)
            commands=tr["actor_residual_executed"]
            states={k:tr[k] for k in STATES}
            assert len(commands)==len(frames)-1 and t!=cfg["test_switch"]
            for i,u in enumerate(commands):
                for k in STATES:
                    np.testing.assert_array_equal(getattr(env.state_0,k).numpy(),states[k][i])
                if i>=max(t,cfg["first_fit_interval"]):
                    examples.append(observation(env));targets.append(u)
                step(env,u,i)
            rec.close()
        print("reconstructed training switch",t,flush=True)
    x,y=map(jnp.asarray,(np.stack(examples),np.stack(targets)))
    def predict(params,batch):
        dist=net.apply(dict(params=params,batch_stats=original.batch_stats),batch,training=False)
        return deterministic_action(dist,action_transform=training.network.action_transform,action_scale=training.network.action_scale)
    def loss(params,x,y):
        return jnp.mean(jnp.square(predict(params,x)-y))
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(cfg["learning_rate"]))
    @jax.jit
    def update(params,state,x,y):
        grad=jax.grad(loss)(params,x,y)
        changes,state=opt.update(grad,state,params)
        return project_unit_parameters(optax.apply_updates(params,changes),training.network.projection_epsilon),state
    params=original.params
    optstate=opt.init(params)
    sample=np.random.default_rng(cfg["seed"])
    before=float(loss(params,x,y))**.5
    t0=perf_counter()
    for _ in range(cfg["updates"]):
        idx=sample.integers(len(x),size=cfg["batch"])
        params,optstate=update(params,optstate,x[idx],y[idx])
    after=float(loss(params,x,y))**.5
    if not np.isfinite(after):raise ValueError("Nonfinite fit")
    dest=out/"receiver.safetensors"
    save_actor_checkpoint(dest,original.replace(params=params),metadata={**meta,"s9_receiver_updates":str(cfg["updates"])})
    fitted,_,_,_=load_policy_for_inference(str(dest),training,jnp.zeros((1,276)),26,deterministic=True,device=device)
    write_json(out/"fit.json",dict(train_examples=len(x),training_action_rms_before=before,training_action_rms_after=after,
        updates=cfg["updates"],wall_s=perf_counter()-t0,checkpoint=file_pin(dest)))
    with np.load(sample_path(cfg["test_switch"])) as tr:
        ref={k:tr[k] for k in (*STATES,"substep_contacts","actor_residual_executed")}
    rows=[]
    for end in cfg["handbacks"]:
        for name,state in (("original",original),("fitted",fitted)):
            env=env_factory()
            rec=SlipRecorder(env)
            branch_actions=[]
            stop=dict(failed=False,truncated=False,termination_causes=[],reason="source final sample")
            for i in range(len(frames)-1):
                if i<=end:
                    for k in STATES:
                        np.testing.assert_array_equal(getattr(env.state_0,k).numpy(),ref[k][i])
                if i<end:u=ref["actor_residual_executed"][i]
                else:
                    predicted,_=act(state,jnp.asarray(observation(env)[None]),key)
                    u=np.asarray(predicted).ravel()
                ended=step(env,u,i)
                branch_actions.append(u.copy())
                rec.end_frame()
                if ended:
                    stop=dict(failed=bool(env.done.numpy()[0]) or i+1<len(frames)-1,truncated=bool(env.truncation.numpy()[0]),
                        termination_causes=[n for n,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]],reason="native episode ended")
                    break
            rec.close()
            trace=rec.materialize()
            np.testing.assert_array_equal(trace["substep_contacts"][:end*40],ref["substep_contacts"][:end*40])
            _,_,again,_=repeat_control_trajectory(env_factory,trace,stop,len(frames))
            for k in (*STATES,"substep_contacts"):np.testing.assert_array_equal(trace[k],again[k])
            mass=float(env.model.body_mass.numpy()[rec.obj_id])
            m,_,g=score(trace,truth,human,frames,env,rec,protocol,"subject9_G07_2",stop,0.)
            phys=one(trace,g,stop,masks,stages,{},rec.obj_id,mass,40)
            n=len(branch_actions)
            loads=trace["substep_contacts"].reshape(n,40,6).mean(1)[:,:2]/(mass*9.81)
            air=masks["airborne_intervals"][:n]
            lift=1000*(trace["body_q"][1:,rec.obj_id,2]-truth[0,2,3])
            post=(np.arange(n)>=end)&air
            sup=post&(loads[:,0]>=.1)&(loads[:,1]<.05)
            lifted=sup&(lift>=.5*m["peak_source_lift_mm"])
            edges=np.diff(np.r_[False,lifted,False].astype(int))
            streak=max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0)
            slip=np.asarray(rec.slip).reshape(n,40,2).sum(1)
            def slip_rms(mask):
                imp,weighted=slip[mask].sum(0)
                return 1000*np.sqrt(weighted/imp) if imp>0 else None
            common=(np.arange(n)>=end)&(np.arange(n)<end+5)
            label=f"{name}_{end}"
            np.savez_compressed(out/(label+".npz"),**trace,actions=np.stack(branch_actions),slip=slip)
            row=dict(receiver=name,handback=end,executed=n,remaining_source_air=int(masks["airborne_intervals"][end:].sum()),
                supported_air_after=int(sup.sum()),raised_streak=int(streak),recovered=bool(streak>=6),
                loaded_slip_first_five_mm_s=slip_rms(common),first_five_observed=int(common.sum()),
                loaded_slip_post_air_mm_s=slip_rms(post),peak_lift_mm=lift.max(),stop=stop,metrics=m,physical=phys,repeat_exact=True)
            rows.append(row);write_json(out/(label+".json"),row)
            print(label,n,int(sup.sum()),int(streak),phys["heldout_gates"]["release"],flush=True)
    write_json(out/"results.json",dict(rows=rows,fit=read(out/"fit.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/s9_receiver_fit.json"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    main(a.config,a.out)

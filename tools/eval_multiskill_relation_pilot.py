"""Unassisted source-clock evaluation of development relation controllers."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import warp as wp
from scipy.spatial.transform import Rotation

from evaluate_flash_wuji_quality import source_truth
from flash_chord.configuration import instantiate_typed
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.environment import WarpRLEnv
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference
from probe_flash_wuji_replay import rebuilt
from run_phase2_online_development import step
from supermimic_research.artifacts import file_pin
from supermimic_research.ego.contact_relations import tangent_path_metrics
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.runtime.flash_quality import STATES,SolverRecorder,repeat_control_trajectory,world_tips
from supermimic_research.strict_json import write_json


class FaceRecorder(SolverRecorder):
    def __init__(self,env,point,radius):
        super().__init__(env)
        self.point=point
        self.radius=radius
        self.work_load=[]
        self.work_support_ids=getattr(env,"wuji_work_support_ids",self.support_ids)
        self.work_front=getattr(env,"wuji_work_front_normal",None)

    def step(self,s0,s1,control,contacts,dt):
        super().step(s0,s1,control,contacts,dt)
        n=int(contacts.rigid_contact_count.numpy()[0])
        a=contacts.rigid_contact_shape0.numpy()[:n];b=contacts.rigid_contact_shape1.numpy()[:n]
        obj0=np.isin(a,self.object_ids);obj1=np.isin(b,self.object_ids)
        pair=(obj0&np.isin(b,self.work_support_ids))|(obj1&np.isin(a,self.work_support_ids))
        local=np.where(obj0[:,None],contacts.rigid_contact_point0.numpy()[:n],contacts.rigid_contact_point1.numpy()[:n])
        mask=pair&(np.linalg.norm(local-self.point,axis=1)<=self.radius)
        if self.work_front is not None:
            cosine=contacts.rigid_contact_normal.numpy()[:n]@self.work_front
            mask &= np.where(obj1,cosine,-cosine)>=np.cos(np.deg2rad(15.))
        normal_load=np.maximum(-np.einsum("ij,ij->i",contacts.force.numpy()[:n,:3],contacts.rigid_contact_normal.numpy()[:n]),0)
        self.work_load.append(float(normal_load[mask].sum()))


def run(args):
    profile = getattr(args, "physics_profile", "legacy")
    if profile == "warp311":
        from supermimic_research.runtime.flash_newton15 import legacy_dof_targets

        with legacy_dof_targets():
            return _run(args, profile)
    return _run(args, profile)


def _run(args, profile):
    start=monotonic()
    wp.set_device("cpu")
    meta=read_checkpoint_metadata(args.actor)
    config=checkpoint_config(meta)
    tc=instantiate_typed(OmegaConf.create(config["training"]),TrainingConfig)
    stage=replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.)
    truth,human,frames=source_truth(args.parquet)
    def factory():
        capacity = {"contact_capacity": 4096} if profile == "warp311" else {}
        e=rebuilt(args.parquet,args.actor,True,**capacity)
        WarpRLEnv(e).set_curriculum(stage)
        e.reset(frame_id=0)
        if e.config.auto_reset or e.config.voc.max_force or e.config.voc.max_torque:
            raise ValueError("Expected unassisted explicit-reset evaluation")
        return e
    env=factory()
    extent=scan_extents_m(args.parquet)
    with np.load(args.parquet.with_name("source_relations.npz")) as z:
        features=z["features"];basis=z["surface_basis"];origin=z["support_origin"]
    assert env.observation_dim+3==242
    brush=bool(features[0,5,0])
    if brush:
        p=truth[0,:3,:3].T@(origin+basis@features[0,5,3:6]-truth[0,:3,3])
        rec=FaceRecorder(env,p,env.config.observation.work_face_radius_m)
    else:
        rec=SolverRecorder(env)
    policy,act,key,_=load_policy_for_inference(str(args.actor),tc,jnp.zeros((1,242)),26,deterministic=True,device=jax.devices("cpu")[0])
    stop=dict(reason="source final sample",failed=False,truncated=False,termination_causes=[])
    actions=[]
    for i in range(len(frames)-1):
        if args.zero_residual:
            action=np.zeros(26,np.float32)
        else:
            obs=np.r_[env.observation.numpy().ravel(),extent]
            value,key=act(policy,jnp.asarray(obs[None]),key)
            action=np.asarray(value).ravel()
        actions.append(action)
        ended=step(env,action,i)
        rec.end_frame()
        if ended:
            stop=dict(failed=bool(env.done.numpy()[0]) or i<len(frames)-2,truncated=bool(env.truncation.numpy()[0]),
                reason="native episode ended",termination_causes=[n for n,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]])
            break
    n=len(actions)
    rec.close();tr=rec.materialize()
    if not all(np.isfinite(tr[k]).all() for k in (*STATES,"substep_contacts","contact_rows")):
        raise FloatingPointError("Non-finite native state or contact data in the evaluated trace")
    make_recorder=(lambda e:FaceRecorder(e,p,env.config.observation.work_face_radius_m)) if brush else SolverRecorder
    _,repeat_rec,rep,end=repeat_control_trajectory(factory,tr,stop,len(frames),recorder_factory=make_recorder)
    if brush:
        np.testing.assert_array_equal(rec.work_load,repeat_rec.work_load)
    for k in (*STATES,"substep_contacts"):
        np.testing.assert_array_equal(tr[k],rep[k])
    assert stop["failed"]==end["failed"] and stop["truncated"]==end["truncated"]
    obj=tr["body_q"][:,rec.obj_id]
    loads=tr["substep_contacts"].reshape(n,40,6).mean(axis=1)
    bw=float(env.model.body_mass.numpy()[rec.obj_id])*9.81
    physical=dict(executed=n,source_intervals=len(frames)-1,stop=stop,source_peak_lift_mm=float(1000*np.ptp(truth[:,2,3])) ,
        peak_lift_mm=float(1000*(obj[:,2]-obj[0,2]).max()),
        position_rms_prefix_mm=float(1000*np.sqrt(np.square(obj[:,:3]-truth[:n+1,:3,3]).sum(1).mean())),
        human_tip_rms_prefix_mm=float(1000*np.sqrt(np.square(world_tips(tr["body_q"],rec.hand)-human[:n+1]).sum(2).mean())),
        max_object_penetration_mm=float(1000*tr["substep_contacts"][:,3].max()),
        max_self_penetration_mm=float(1000*tr["substep_contacts"][:,4].max()),
        hand_loaded_and_table_unloaded=int(((loads[:,0]>=.1*bw)&(loads[:,1]<.05*bw)).sum()))
    if brush:
        protocol=json.loads(Path("configs/multiskill_relation_pilot.json").read_bytes())
        lo,hi=protocol["brush_probe_frames"]
        intended=(frames[:-1]>=lo)&(frames[:-1]<hi)
        with np.load(args.parquet.with_name("source_relations.npz")) as z:
            if "intended_work_intervals" in z:
                intended=z["intended_work_intervals"]
                if intended.shape!=(len(frames)-1,) or intended.dtype!=bool:
                    raise ValueError("Invalid source work interval mask")
        subset=intended[:n]
        work_load=np.array(rec.work_load).reshape(n,40).mean(axis=1)
        tr["brush_face_normal_load_N"]=work_load
        actual=((Rotation.from_quat(obj[:,3:]).apply(p)+obj[:,:3]-origin)@basis)[:,:2]
        src=features[:n+1,5,3:5].astype(float)
        physical.update(intended_work_intervals=int(intended.sum()),observed_work_intervals=int(subset.sum()),
            loaded_work_intervals=int((subset&(work_load>=.1*bw)&(loads[:,0]>=.1*bw)).sum()),
            observed_stroke=tangent_path_metrics(src,actual,subset) if subset.any() else None)
    if getattr(args,"reorientation_frames",None):
        first,last=args.reorientation_frames
        lo,=np.flatnonzero(frames==first); hi,=np.flatnonzero(frames==last)
        if hi<=lo:
            raise ValueError("Expected an increasing source-frame window")
        observed=max(0,min(n,hi)-lo)
        metric=dict(source_frames=[first,last],intervals=int(hi-lo),observed_intervals=int(observed),
                    complete=bool(n>=hi),rotation_rmse_deg=None,loaded_intervals=0)
        if observed:
            sl=slice(lo,lo+observed+1)
            palm=tr["body_q"][sl,rec.hand.palm_frame.body_id]
            with np.load(args.parquet.with_name("reference_inputs.npz")) as z:
                src_wrist=Rotation.from_quat(z["robot_root_wxyz"][sl],scalar_first=True)
            target=src_wrist.inv()*Rotation.from_matrix(truth[sl,:3,:3])
            actual=Rotation.from_quat(palm[:,3:]).inv()*Rotation.from_quat(obj[sl,3:])
            angle=np.rad2deg((target.inv()*actual).magnitude())
            load=loads[lo:lo+observed]
            metric.update(rotation_rmse_deg=float(np.sqrt(np.mean(angle**2))),
                          loaded_intervals=int(((load[:,0]>=.1*bw)&(load[:,1]<.05*bw)).sum()))
        physical["sdk_wrist_relative_object_orientation"]=metric
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/"trace.npz",**tr,actor_residual_executed=np.stack(actions))
    binding=dict(object_body=int(rec.obj_id),object_shapes=rec.object_ids.tolist(),hand_shapes=rec.hand_ids.tolist(),
                 digit_shapes=[[idx for link in rec.hand.link_geometry if f"finger{k}_" in link.link_name
                               for idx in link.shape_ids] for k in range(1,6)],
                 mass_kg=bw/9.81)
    result = dict(actor=file_pin(args.actor),reference=file_pin(args.parquet),physics=physical,contact_binding=binding,
                  zero_residual=args.zero_residual,training_steps=int(meta["environment_steps"]),
                  repeat_exact=True,seconds=monotonic()-start)
    if profile == "warp311":
        from importlib.metadata import version

        result["physics_profile"] = profile
        result["solver_versions"] = {name: version(name) for name in ("newton", "mujoco", "mujoco-warp")}
    write_json(args.out/"result.json",result)
    print(n,len(frames)-1,stop["termination_causes"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("actor","parquet","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--zero-residual",action="store_true")
    p.add_argument("--reorientation-frames",type=int,nargs=2)
    p.add_argument("--physics-profile", choices=("legacy", "warp311"), default="legacy")
    run(p.parse_args())

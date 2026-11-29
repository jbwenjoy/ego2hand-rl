"""Replay the recorded whiteboard actuator bus with one or two physics steps per command."""
from dataclasses import replace
from pathlib import Path
import json,hashlib
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation as R
from omegaconf import OmegaConf
from eval_multiskill_relation_pilot import FaceRecorder,rebuilt,WarpRLEnv,instantiate_typed,TrainingConfig,checkpoint_config,read_checkpoint_metadata,source_truth
from supermimic_research.runtime.flash_quality import COMMANDS,STATES

OUT=Path("runs/contact_timestep_closeout_v1")
SRC=Path("runs/multiskill_oakink_wipe_adaptation_compact_v1/cold_279040_a1")
read=lambda p:json.loads(p.read_bytes())
def run(factor):
    report=read(SRC/"result.json")
    actor=Path(report["actor"]["path"]);pq=Path(report["reference"]["path"])
    for path,key in [(actor,"actor"),(pq,"reference")]:assert hashlib.sha256(path.read_bytes()).hexdigest()==report[key]["sha256"]
    truth,human,frames=source_truth(pq)
    meta=read_checkpoint_metadata(actor);cfg=checkpoint_config(meta)
    tc=instantiate_typed(OmegaConf.create(cfg["training"]),TrainingConfig)
    env=rebuilt(pq,actor,True);WarpRLEnv(env).set_curriculum(replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.));env.reset(frame_id=0)
    assert not env.config.auto_reset and not env.config.voc.max_force and not env.config.voc.max_torque
    z=np.load(pq.with_name("source_relations.npz"));origin=z["support_origin"];basis=z["surface_basis"];intended=z["intended_work_intervals"]
    point=truth[0,:3,:3].T@(origin+basis@z["features"][0,5,3:6]-truth[0,:3,3])
    rec=FaceRecorder(env,point,env.config.observation.work_face_radius_m)
    with np.load(SRC/"trace.npz") as saved: orig={k:saved[k] for k in [*STATES,*["command_"+k for k in COMMANDS],"brush_face_normal_load_N","substep_contacts"]}
    for k in STATES:np.testing.assert_array_equal(getattr(env.state_0,k).numpy(),orig[k][0])
    sub=env.config.sim.substeps;n=len(orig["joint_q"])-1;dt=env.sim_dt/factor
    assert n==126 and sub==40 and np.isclose(dt*factor*sub,1/30)
    stops=[]
    for i in range(n):
        env.timestep.assign(np.array([i],dtype=np.int32));env.episode_step.assign(np.array([i],dtype=np.int32));env.command.gather(env.timestep)
        for tick in range(i*sub,(i+1)*sub):
            for k in COMMANDS:getattr(env.control,k).assign(orig["command_"+k][tick])
            for repeat in range(factor):
                s0,s1=env.state_0,env.state_1;s0.clear_forces()
                env.solver.step(s0,s1,env.control,env.contacts,dt)
                if env.joint_actuator_limits is not None:
                    env.joint_actuator_limits.enforce_velocity(s1);newton.eval_fk(env.model,s1.joint_q,s1.joint_qd,s1)
                env.state_0,env.state_1=s1,s0
        rec.end_frame();env.termination.evaluate(env.state_0.body_q,env.timestep)
        causes=[name for name,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]]
        if causes:stops.append(dict(interval=i+1,causes=causes))
    rec.close();tr=rec.materialize()
    for k in COMMANDS:np.testing.assert_array_equal(tr["command_"+k],np.repeat(orig["command_"+k],factor,axis=0))
    sub*=factor
    loads=np.mean(tr["substep_contacts"].reshape(n,sub,6),axis=1)
    work=np.mean(np.array(rec.work_load).reshape(n,sub),axis=1);obj=tr["body_q"][:,rec.obj_id]
    if factor==1:
        for k in STATES:np.testing.assert_array_equal(tr[k],orig[k])
        np.testing.assert_array_equal(tr["substep_contacts"],orig["substep_contacts"])
        np.testing.assert_array_equal(work,orig["brush_face_normal_load_N"])
    mass=report["contact_binding"]["mass_kg"];bw=mass*9.81
    rows=tr["contact_rows"];a,b=rows[:,:2].T;obj0=np.isin(a,rec.object_ids);obj1=np.isin(b,rec.object_ids)
    hand=(obj0&np.isin(b,rec.hand_ids))|(obj1&np.isin(a,rec.hand_ids))
    ticks=np.repeat(np.arange(n*sub),np.diff(tr["contact_offsets"]))//sub
    up=np.bincount(ticks[hand],weights=rows[hand,8]*np.where(obj0[hand],1.,-1.),minlength=n)/(sub*bw)
    yes=(up>=.1)&(loads[:,1]<.05*bw)
    poserr=np.linalg.norm(obj[:,:3]-truth[:n+1,:3,3],axis=1)*1000
    roterr=np.rad2deg((R.from_quat(obj[:,3:]).inv()*R.from_matrix(truth[:n+1,:3,:3])).magnitude())
    pts=R.from_quat(obj[:,3:]).apply(point)+obj[:,:3]
    mesh=env.solver.mj_model
    physical=dict(dt=dt,frames=frames[:n+1].tolist(),stops=stops[:1],original_steps=n*40,simulated_steps=n*sub,
        config_termination=cfg["env"]["termination"],supported=int(yes.sum()),longest_support=max((len(g) for g in np.split(np.flatnonzero(yes),np.where(np.diff(np.flatnonzero(yes))>1)[0]+1)),default=0),
        work_face_loaded_frames=np.flatnonzero(work>=.1*bw).tolist(),first_intended_interval=int(np.flatnonzero(intended)[0]),eligible_work=int(intended.sum()),
        loaded_work=int(np.sum(intended[:n]&(loads[:,0]>=.1*bw)&(work>=.1*bw))),
        peak_lift_mm=float(np.max(obj[:,2]-obj[0,2])*1000),source_lift_at_end_mm=float((truth[n,2,3]-truth[0,2,3])*1000),
        final_position_error_mm=float(poserr[-1]),final_orientation_error_deg=float(roterr[-1]),rms_position_mm=float(np.sqrt(np.mean(poserr**2))),
        peak_work_face_bw=float(work.max()/bw),object_pen_mm=float(tr["substep_contacts"][:,3].max()*1000),self_pen_mm=float(tr["substep_contacts"][:,4].max()*1000),
        final_xyz_error_mm=((obj[-1,:3]-truth[n,:3,3])*1000).tolist())
    np.savez_compressed(OUT/f"wipe_{factor}.npz",obj=obj,work_face_bw=work/bw,hand_up_bw=up,hand_normal_bw=loads[:,0]/bw,support_bw=loads[:,1]/bw,
        work_point_world=pts,source_pose=truth[:n+1],poserr=poserr,roterr=roterr)
    (OUT/f"wipe_{factor}.json").write_text(json.dumps(physical,indent=2))
    print(factor,{k:v for k,v in physical.items() if k not in ("frames","config_termination")},flush=True)

if __name__=="__main__":
    wp.set_device("cpu")
    for factor in (1,2):run(factor)

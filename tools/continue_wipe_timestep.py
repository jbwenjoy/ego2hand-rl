"""Continue the surviving fine-step branch with the frozen actor after the recorded prefix."""
from replay_wipe_timestep import *
from eval_multiskill_relation_pilot import scan_extents_m,load_policy_for_inference,jax,jnp,step

def main():
    wp.set_device("cpu");report=read(SRC/"result.json");actor=Path(report["actor"]["path"]);pq=Path(report["reference"]["path"])
    meta=read_checkpoint_metadata(actor);tc=instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig)
    env=rebuilt(pq,actor,True);WarpRLEnv(env).set_curriculum(replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.));env.reset(frame_id=0)
    assert not env.config.auto_reset and not env.config.voc.max_force and not env.config.voc.max_torque and env._step_graph is None
    truth,human,frames=source_truth(pq);z=np.load(pq.with_name("source_relations.npz"))
    origin=z["support_origin"];basis=z["surface_basis"];point=truth[0,:3,:3].T@(origin+basis@z["features"][0,5,3:6]-truth[0,:3,3])
    rec=FaceRecorder(env,point,env.config.observation.work_face_radius_m)
    policy,act,key,_=load_policy_for_inference(str(actor),tc,jnp.zeros((1,242)),26,deterministic=True,device=jax.devices("cpu")[0])
    extent=scan_extents_m(pq)
    with np.load(SRC/"trace.npz") as a:saved={k:a[k] for k in [*["command_"+k for k in COMMANDS],"actor_residual_executed"]}
    prefix=np.load(OUT/"wipe_2.npz")["obj"];n=len(prefix)-1;middle=env.model.state();ticks=0
    actions=[]
    def split(s0,s1,ctrl,contacts,dt):
        nonlocal ticks
        if ticks<len(saved["command_joint_f"]):
            for k in COMMANDS:getattr(ctrl,k).assign(saved["command_"+k][ticks])
        rec.step(s0,middle,ctrl,contacts,dt/2)
        if env.joint_actuator_limits is not None:
            env.joint_actuator_limits.enforce_velocity(middle);newton.eval_fk(env.model,middle.joint_q,middle.joint_qd,middle)
        middle.clear_forces()
        rec.step(middle,s1,ctrl,contacts,dt/2)
        ticks+=1
    env.solver.step=split
    for i in range(len(frames)-1):
        if i<n: action=saved["actor_residual_executed"][i]
        else:
            out,key=act(policy,jnp.asarray(np.r_[env.observation.numpy().ravel(),extent][None]),key)
            action=np.asarray(out).ravel();actions.append(action)
        ended=step(env,action,i);rec.end_frame()
        if i<n:np.testing.assert_array_equal(env.state_0.body_q.numpy()[rec.obj_id],prefix[i+1]);assert not ended
        if ended:break
    causes=[k for k,v in zip(env.termination.cause_names,env.termination.cause_arrays) if v.numpy()[0]]
    rec.close();tr=rec.materialize();tot=i+1;obj=tr["body_q"][:,rec.obj_id]
    for k in COMMANDS:np.testing.assert_array_equal(tr["command_"+k][:n*80],np.repeat(saved["command_"+k],2,axis=0))
    # The exact commands issued by the continuation are kept for independent replay.
    np.savez_compressed(OUT/"wipe_fine_suffix.npz",**{k:tr["command_"+k][n*80::2] for k in COMMANDS},actions=np.asarray(actions),obj=obj[n:])
    bw=report["contact_binding"]["mass_kg"]*9.81;work=np.array(rec.work_load).reshape(tot,80).mean(1)/bw;loads=tr["substep_contacts"].reshape(tot,80,6).mean(1)
    rerr=np.rad2deg((R.from_quat(obj[-1,3:]).inv()*R.from_matrix(truth[tot,:3,:3])).magnitude());diff=(obj[-1,:3]-truth[tot,:3,3])*1000
    data=dict(total=tot,matched_prefix=n,new_intervals=tot-n,stop_causes=causes,
         peak_lift_mm=float(np.max(obj[:,2]-obj[0,2])*1000),stop_position_error_mm=float(np.linalg.norm(diff)),stop_rotation_error_deg=float(rerr),stop_xyz_error_mm=diff.tolist(),
         work_face_intervals=np.flatnonzero(work>=.1).tolist(),max_work_face_bw=float(work.max()),
         observed_intended=int(z["intended_work_intervals"][:tot].sum()),loaded_intended=int((z["intended_work_intervals"][:tot]&(loads[:,0]>=.1*bw)&(work>=.1)).sum()))
    (OUT/"wipe_fine_continuation.json").write_text(json.dumps(data,indent=2));print(data)
if __name__=="__main__":main()

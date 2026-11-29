"""Reconstruct observable phase-28 physics and step its original action with a fresh solver cache."""
import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import newton
import numpy as np
from safetensors import safe_open
import warp as wp

from collect_phase2_contact_branches import contact_variant
from probe_flash_wuji_replay import rebuilt
from flash_chord.training.environment import WarpRLEnv
from supermimic_research.strict_json import write_json


def experiment(args,device,obs,ctx,action):
    wp.set_device(device)
    env=rebuilt(args.parquet,args.checkpoint,True)
    contact_variant(env,6)
    frame=int(round(ctx[3]*(env.reference.num_frames-1)))
    env.reset(frame_id=frame)
    if env.object_control_scale.numpy().any() or np.any(ctx[:2]):raise ValueError("Unexpected assistance")
    hand=env.scene.layout.hand("right"); obj=env.scene.objects[0]
    q=env.state_0.joint_q.numpy()
    q[list(hand.wrist_pos_q_ids)]=obs[:3]
    q[hand.wrist_orient_q_id:hand.wrist_orient_q_id+4]=obs[[4,5,6,3]]
    q[list(obj.root.free_q_ids)]=np.r_[obs[53:56],obs[[57,58,59,56]]]
    fingers=list(hand.finger_dof_ids)
    lo=env.model.joint_limit_lower.numpy()[fingers];hi=env.model.joint_limit_upper.numpy()[fingers]
    q[list(hand.finger_q_ids)]=lo+(hi-lo)*(.5+.5*obs[13:33])
    env.state_0.joint_q.assign(q)
    def measure(velocity):
        env.state_0.joint_qd.assign(velocity.astype("f4"))
        newton.eval_fk(env.model,env.state_0.joint_q,env.state_0.joint_qd,env.state_0)
        o=env.observation_strategy.compute(env.state_0).numpy().ravel()
        env._compute_critic_context(env.state_0,env.critic_context)
        c=env.critic_context.numpy().ravel()
        return o,c,np.r_[o[7:13],o[33:53],c[4:10]]
    dofs=[*hand.wrist_pos_dof_ids,*hand.wrist_orient_dof_ids,*fingers,*obj.root.free_dof_ids]
    zero=env.state_0.joint_qd.numpy()*0
    columns=[]
    for d in dofs:
        v=zero.copy();v[d]=1
        columns.append(measure(v)[2])
    zero[dofs]=np.linalg.solve(np.stack(columns,1).astype(float),np.r_[obs[7:13],obs[33:53],ctx[4:10]])
    o,c,_=measure(zero)
    error=float(max(abs(o[:60]-obs[:60]).max(),abs(c[4:]-ctx[4:]).max()))
    if error>2e-5:raise ValueError(f"Observable state reconstruction failed: {error}, largest entry {np.argmax(abs(o[:60]-obs[:60]))}")
    rows=[]
    orig=env.solver.step
    if getattr(args,"contact_audit",False):
        import mujoco
        model=env.solver.mj_model
        mirror=mujoco.MjData(model)
        shape_ids=env.solver.mjc_geom_to_newton_shape.numpy()[0]
        ids=dict(box=obj.shapes.ids(),table=env.scene.support.shapes.ids(),
                 hand=[s for link in hand.link_geometry for s in link.shape_ids])
        owners={s:k for k,shapes in ids.items() for s in shapes}
        def geometry(state):
            env.solver._update_mjc_data(mirror,env.model,state)
            mujoco.mj_forward(model,mirror)
            groups={k:[] for k in ("box_hand","box_table","hand_hand","hand_table")}
            for contact in mirror.contact:
                gs=[int(g) for g in contact.geom]
                k="_".join(sorted(owners[int(shape_ids[g])] for g in gs))
                if k in groups:
                    groups[k].append(dict(pair=[model.geom(g).name for g in gs],distance_mm=1000*float(contact.dist)))
            return groups
    def observe(s0,s1,u,contacts,dt):
        before=geometry(s0) if getattr(args,"contact_audit",False) else None
        orig(s0,s1,u,contacts,dt)
        d=env.solver.mjw_data
        row={}
        for name,value in (("q",s1.joint_q),("qd",s1.joint_qd),("qacc",d.qacc),("warmstart",d.qacc_warmstart)):
            a=value.numpy()
            row[name]=dict(nonfinite=int((~np.isfinite(a)).sum()),finite_absmax=float(np.max(abs(a[np.isfinite(a)]),initial=0.)))
        if before is not None:row["geometry_before_step"]=before
        rows.append(row)
    env.solver.step=observe
    env.step(wp.array(action.reshape(env.action_input.shape),dtype=wp.float32,device=env.device))
    nn=env.observation_strategy.compute(env.state_0).numpy();env._compute_critic_context(env.state_0,env.critic_context)
    return dict(device=device,source_local_frame=frame,observable_reconstruction_max_error=error,
        done=bool(env.done.numpy()[0]),terminal_obs_nonfinite=int((~np.isfinite(nn)).sum()),
        next_ctx_nonfinite=int((~np.isfinite(env.critic_context.numpy())).sum()),substeps=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","parquet","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--contact-audit",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda:0"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    with safe_open(str(a.checkpoint.with_name("replay_1088256.safetensors")),framework="np") as s:
        def row(key,i):return s.get_tensor(f"state.{key:04d}")[i].copy()
        # Three-step suffix at phase 25 is nonterminal/finite; phases 26,27,28 point
        # to the same first terminal successor. The next current row is a reset.
        assert not row(3,32531) and np.isfinite(row(5,32531)).all()
        slots=(32723,32915,33107)
        for i in slots:
            assert row(3,i) and not row(4,i)
            np.testing.assert_array_equal(row(5,i),row(5,slots[0]))
        obs,ctx,action=[row(k,33107) for k in (0,6,1)]
        reset=row(0,33299)
        archive=dict(slots=slots,phase=[float(row(6,i)[3]*154) for i in slots],
            bad_terminal_dims=np.flatnonzero(~np.isfinite(row(5,33107))).tolist(),
            raw_pending_bad_context_dims=np.flatnonzero(~np.isfinite(s.get_tensor("state.0015")[0,147])).tolist(),
            current_finite=bool(np.isfinite(obs).all() and np.isfinite(ctx).all()),
            action_min=float(action.min()),action_max=float(action.max()),object_velocity=ctx[4:].tolist(),
            reset_obs_finite=bool(np.isfinite(reset).all()),reset_reference_phase=float(row(6,33299)[3]),
            following_pending_terminated=s.get_tensor("state.0011")[:,147].tolist())
    write_json(a.out/"historical.json",archive)
    for device in ((a.device,) if a.device else ("cpu","cuda:0")):
        result=experiment(a,device,obs,ctx,action)
        write_json(a.out/(device.split(":")[0]+".json"),result)
        print(device,result["observable_reconstruction_max_error"],result["terminal_obs_nonfinite"],flush=True)

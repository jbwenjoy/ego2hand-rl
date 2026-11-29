"""Subdivide every original MuJoCo tick, holding its reconstructed command constant."""
import hashlib,json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

SRC=Path("runs/g2_wuji_native_v1/coffee_fixed_placement_search");OUT=Path("runs/contact_timestep_closeout_v1")
def run(factor):
    ref=np.load(SRC/"arm_hand_reference.npz");baseline=np.load(SRC/"independent_replay.npz")
    m=mujoco.MjModel.from_xml_path(str(SRC/"ego_g2.xml"));dt=m.opt.timestep;m.opt.timestep=dt/factor
    d=mujoco.MjData(m);d.qpos[:]=baseline["qpos"][0];mujoco.mj_forward(m,d)
    actuated=m.actuator_trnid[:,0];fixed=d.qpos[m.jnt_qposadr[actuated]].copy()
    ids=[int(np.flatnonzero(actuated==m.joint(str(k)).id)[0]) for k in ref["joint_names"]]
    hand={i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith("r_")}
    table=m.geom("pickup_table").id;gobj=m.geom("ego_object_collision").id;body=m.geom_bodyid[gobj]
    off=m.jnt_qposadr[m.joint("ego_object_free").id];bw=m.body_mass[body]*9.81
    targets=ref["arm_and_fingers"];truth=ref["object_reference"];air=np.load("runs/multiskill_independent_pick_extra_2/stages.npz")["airborne"]
    qs=[d.qpos.copy()];c=0;forces=[];peak=0.;bus=hashlib.sha256()
    for i in range(len(targets)-1):
        end=round((i+1)/(30*dt));count=end-c;load=np.zeros(3)
        for k in range(count):
            alpha=(k+1)/count
            fixed[ids]=(1-alpha)*targets[i]+alpha*targets[i+1];bus.update(fixed.tobytes())
            for repeat in range(factor):
                d.ctrl[:]=fixed
                assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
                mujoco.mj_step(m,d)
                for index,contact in enumerate(d.contact):
                    a,b=map(int,contact.geom)
                    if gobj not in (a,b):continue
                    other=a if b==gobj else b;w=np.zeros(6);mujoco.mj_contactForce(m,d,index,w)
                    world=contact.frame.reshape(3,3).T@w[:3]*(1 if b==gobj else -1)
                    if other in hand:load[:2]+=[world[2],max(0.,w[0])]
                    if other==table:load[2]+=max(0.,w[0])
                    peak=max(peak,-float(contact.dist)*1000)
        c=end;mujoco.mj_kinematics(m,d);qs.append(d.qpos.copy());forces.append(load/(count*factor*bw))
    qs=np.array(qs);forces=np.array(forces)
    if factor==1:np.testing.assert_array_equal(qs,baseline["qpos"])
    pos=1000*np.linalg.norm(qs[:,off:off+3]-truth[:,:3,3],axis=1)
    ang=np.rad2deg((Rotation.from_quat(qs[:,off+3:off+7],scalar_first=True).inv()*Rotation.from_matrix(truth[:,:3,:3])).magnitude())
    result=dict(dt=m.opt.timestep,frames=len(qs),steps=c*factor,command_sha256=bus.hexdigest(),supported_high=int(np.sum(air&(forces[:,0]>=.1)&(forces[:,2]<.05))),high=int(air.sum()),
                mean_upward_high_bw=float(forces[air,0].mean()),release_last_three=bool(np.all(forces[-3:,1]<.05) and np.all(forces[-3:,2]>=.7)),
                min_terminal_table_bw=float(forces[-3:,2].min()),max_terminal_hand_bw=float(forces[-3:,1].max()),max_lift_mm=float((qs[:,off+2]-qs[0,off+2]).max()*1000),
                pos_rms_mm=float(np.sqrt(np.mean(pos**2))),end_mm=float(pos[-1]),rot_rms_deg=float(np.sqrt(np.mean(ang**2))),depth_mm=peak)
    np.savez_compressed(OUT/f"coffee_{factor}.npz",qpos=qs,forces_bw=forces,poserr=pos,angle=ang,high=air)
    (OUT/f"coffee_{factor}.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)
    return result

if __name__=="__main__":
    a,b=run(1),run(2);assert a["command_sha256"]==b["command_sha256"]

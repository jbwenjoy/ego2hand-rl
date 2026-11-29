"""Audit G2 wrist reachability and replay native arm/finger joint targets for an Ego reference."""
import argparse
from pathlib import Path
import json
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from supermimic_research.assets.g2_wuji import compose_object_scene,hand_frames,official_scene,transform,velocity_limits
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.strict_json import write_json


def read(p):
    return json.loads(p.read_bytes())


def safe_pin(r):
    s=r["path"]
    if s.startswith("/mnt/d/") and not Path(s).is_file():
        r=dict(r,path="D:/"+s[7:])
    return verify_file_pin(r)


def state_fk(model,data):
    mujoco.mj_kinematics(model,data)
    mujoco.mj_comPos(model,data)


class WristIK:
    def __init__(self,model,data,hand,clearance_aware=False):
        self.m,self.d,self.hand=model,data,hand
        self.arm=np.array([model.joint(f"Joint{j}_R").id for j in range(1,8)])
        self.ids=np.r_[self.arm,hand.joints];self.adr=model.jnt_qposadr[self.ids]
        self.dof=model.jnt_dofadr[self.ids]
        self.lo,self.hi=model.jnt_range[self.ids].T
        self.jp=np.zeros((3,model.nv));self.jr=np.zeros_like(self.jp)
        self.mid_bodies=model.jnt_bodyid[hand.joints.reshape(5,4)[:,3]]
        self.table=model.geom("pickup_table").id
        self.arm_shapes=[i for i in range(model.ngeom)
                         if model.body(model.geom_bodyid[i]).name in {f"Link{k}_R" for k in range(1,8)}
                         and (model.geom_contype[i] or model.geom_conaffinity[i])]
        self.clearance_aware=clearance_aware

    def arm_clearance(self,dof):
        """Penalize the right arm within 3 mm of the finite, fixed table."""
        model,d=self.m,self.d
        mujoco.mj_collision(model,d)
        gaps={}
        for c in d.contact:
            a,b=map(int,c.geom)
            if self.table not in (a,b):continue
            other=b if a==self.table else a
            if other not in gaps or c.dist<gaps[other][0]:
                gaps[other]=(float(c.dist),c.pos.copy(),c.frame[:3].copy()*(1 if a==self.table else -1))
        errors=np.zeros(len(self.arm_shapes));jac=np.zeros((len(errors),len(dof)))
        witness=np.zeros(6)
        for idx,g in enumerate(self.arm_shapes):
            if g in gaps:
                gap,point,normal=gaps[g]
            else:
                gap=mujoco.mj_geomDistance(model,d,self.table,g,.003,witness)
                if gap>=.003:continue
                vec=witness[3:]-witness[:3];norm=np.linalg.norm(vec)
                if norm<1e-10:continue
                point=witness[3:];normal=vec/norm*np.sign(gap)
            if gap>=.003:continue
            mujoco.mj_jac(model,d,self.jp,self.jr,point,model.geom_bodyid[g])
            errors[idx]=(gap-.003)/.0007
            jac[idx]=normal@self.jp[:,dof]/.0007
        return errors,jac

    def solve(self,target,initial,low,high,finger_points=None,posture=None,max_eval=45):
        joint=finger_points is not None
        width=27 if joint else 7
        adr=self.adr[:width];dof=self.dof[:width]
        last=None;cache={}
        def evaluate(q):
            nonlocal last
            if last is not None and np.array_equal(last,q):return
            last=q.copy();self.d.qpos[adr]=q;state_fk(self.m,self.d)
            current=self.hand.wrist_pose(self.d);w=self.hand.wrist
            angle=Rotation.from_matrix(current[:3,:3]@target[:3,:3].T).as_rotvec()
            mujoco.mj_jacBody(self.m,self.d,self.jp,self.jr,w)
            x,y,z=angle;skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            theta=np.linalg.norm(angle)
            factor=1./12 if theta<1e-5 else (1-.5*theta/np.tan(.5*theta))/(theta*theta)
            dlog=np.eye(3)-.5*skew+factor*(skew@skew)
            values=[(current[:3,3]-target[:3,3])/.005, angle/.07]
            rows=[self.jp[:,dof]/.005,dlog@self.jr[:,dof]/.07]
            if joint:
                # Preserve a contact-relevant tip and one distal hinge landmark per digit.
                for body,goal,scale in zip(np.r_[self.hand.tips,self.mid_bodies],finger_points,[.009]*5+[.025]*5,strict=True):
                    mujoco.mj_jacBody(self.m,self.d,self.jp,self.jr,body)
                    values.append((self.d.xpos[body]-goal)/scale)
                    rows.append(self.jp[:,dof]/scale)
                values.append(.45*(q[7:]-posture));rows.append(.45*np.eye(width)[7:])
            values.append(.04*(q-initial));rows.append(.04*np.eye(width))
            if self.clearance_aware:
                error,derivative=self.arm_clearance(dof)
                values.append(error);rows.append(derivative)
            cache['v']=np.concatenate(values);cache['j']=np.vstack(rows)
        def fun(q):evaluate(q);return cache['v']
        def jac(q):evaluate(q);return cache['j']
        sol=least_squares(fun,np.clip(initial,low,high),jac=jac,bounds=(low,high),max_nfev=max_eval,
                          ftol=1e-6,xtol=1e-6,gtol=1e-6)
        evaluate(sol.x)
        return sol.x.copy()


def reach_error(actual,desired):
    pos=1000*np.linalg.norm(actual[...,:3,3]-desired[...,:3,3],axis=-1)
    rot=np.rad2deg((Rotation.from_matrix(actual[...,:3,:3]).inv()*Rotation.from_matrix(desired[...,:3,:3])).magnitude())
    return pos,rot


def contact_summary(model,data,table_id,robot_bodies,right_arm):
    # These are active pairs under the official model filters, including its exclusions.
    self_depth=table_depth=arm_table_depth=0.
    for c in data.contact:
        a,b=map(int,c.geom);ba,bb=model.geom_bodyid[[a,b]]
        depth=max(0.,-float(c.dist)*1000)
        if ba in robot_bodies and bb in robot_bodies:self_depth=max(self_depth,depth)
        if table_id in (a,b):
            other=bb if a==table_id else ba
            if other in robot_bodies:table_depth=max(table_depth,depth)
            if other in right_arm:arm_table_depth=max(arm_table_depth,depth)
    return [self_depth,table_depth,arm_table_depth]


def pose_array(rotation,translation):
    pose=np.tile(np.eye(4),(len(translation),1,1));pose[:,:3,:3]=rotation;pose[:,:3,3]=translation
    return pose


def run(args):
    start=time.monotonic()
    directory=args.out.resolve();directory.mkdir(parents=True,exist_ok=False)
    base=args.assets.resolve();official,q_init=official_scene(base);native=hand_frames(official,g2=True)
    old=mujoco.MjModel.from_binary_path(str(args.reference_model));former=hand_frames(old,g2=False)
    e=read(args.manifest);coords=args.manifest.with_name('reference_inputs.npz');physics=e['physics'];desk=physics['table']
    if not np.allclose(desk['unit_normal'],[0,0,1]):raise ValueError("This first target uses a horizontal registered table")
    with np.load(coords) as z:
        sdk=pose_array(Rotation.from_quat(z['robot_root_wxyz'],scalar_first=True).as_matrix(),z['robot_root_position'])
        finger_sdk=z['robot_joint_positions'].copy()
        obj=pose_array(Rotation.from_quat(z['object_body_wxyz'][:,0],scalar_first=True).as_matrix(),z['object_body_position'][:,0])
        frames=z['frames']
    old_data=mujoco.MjData(old)
    with np.load(args.trace) as z:
        q=z['joint_q']
        if len(q)!=len(frames):raise ValueError("Choose a recorded complete trajectory")
        actual=pose_array(Rotation.from_quat(q[:,3:7]).as_matrix(),q[:,:3])
        fingers=q[:,7:27].copy()
        # The floating-wrist coordinates are checked against the recorded palm body.
        initial=np.flatnonzero(np.linalg.norm(z['body_q'][0,:,:3]-actual[0,:3,3],axis=1)<2e-6)
        palms=[i for i in initial if np.allclose(z['body_q'][:,i,:3],actual[:,:3,3],atol=1e-6) and
               np.allclose(Rotation.from_quat(z['body_q'][:,i,3:]).as_matrix(),actual[:,:3,:3],atol=2e-6)]
        if len(palms)!=1:raise ValueError("Recorded native palm identity is ambiguous")
    old_q=old.jnt_qposadr[former.joints]
    mids=old.jnt_bodyid[former.joints.reshape(5,4)[:,3]]
    landmarks=[]
    for w,qf in zip(actual,fingers,strict=True):
        old_data.qpos[:3]=w[:3,3];old_data.qpos[3:7]=Rotation.from_matrix(w[:3,:3]).as_quat(scalar_first=True)
        old_data.qpos[old_q]=qf;state_fk(old,old_data)
        landmarks.append(np.vstack((former.tip_positions(old_data),old_data.xpos[mids])))
    landmarks=np.stack(landmarks)
    dots=(native.neutral_axes*former.neutral_axes).sum(1);signs=np.where(dots>=0,1.,-1.)
    if np.min(np.abs(dots))<.75:raise ValueError("Finger axis correspondence needs explicit review")
    alignment=former.palm_in_wrist@np.linalg.inv(native.palm_in_wrist)
    target_local=(actual if args.screen_recorded_motion else sdk)@alignment
    d=mujoco.MjData(official);d.qpos[:]=q_init;state_fk(official,d)
    table=official.geom('pickup_table').id;top=d.geom_xpos[table,2]+official.geom_size[table,2]
    probe=WristIK(official,d,native,args.clearance_aware);home=q_init[probe.adr[:7]]
    # Search one constant transform for the ENTIRE source using SDK geometry only.
    # For the source tabletop all rotations are yaw rotations; no pitch or rescaling.
    sample=np.unique(np.rint(np.linspace(0,len(frames)-1,17 if args.screen_recorded_motion else 9)).astype(int))
    source_mesh=trimesh.load_mesh(safe_pin(next(x for x in e['asset_pins'] if x['path'].replace(chr(92),'/').endswith('/collision.obj'))),process=False)
    vertices=source_mesh.convex_hull.vertices
    choices=[];best=None
    yaws=range(-180,180,45) if args.screen_recorded_motion else (0,-90,90,180)
    xs=(.48,.58,.70,.82) if args.screen_recorded_motion else (.60,.73,.85)
    ys=(-.32,-.20,-.08,.04) if args.screen_recorded_motion else (-.22,-.08)
    for yaw in yaws:
        rot=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
        for x in xs:
            for y in ys:
                shift=np.r_[np.array([x,y])-(rot@obj[0,:3,3])[:2],top-desk['z_intercept_m']]
                xf=transform(shift,rot);goal=xf@target_local
                footprint=vertices@(xf@obj)[:,:3,:3].transpose(0,2,1)+(xf@obj)[:,None,:3,3]
                if np.any(np.abs(footprint[:,:,:2]-d.geom_xpos[table,:2])>official.geom_size[table,:2]):continue
                prev=home.copy();errors=[];arm_depth=[]
                for i in sample:
                    prev=probe.solve(goal[i],prev,probe.lo[:7],probe.hi[:7],max_eval=34)
                    errors.append(reach_error(native.wrist_pose(d),goal[i]))
                    if args.clearance_aware:
                        mujoco.mj_collision(official,d)
                        arm_depth.append(max([0.]+[-1000*c.dist for c in d.contact
                            if table in c.geom and any(int(g) in probe.arm_shapes for g in c.geom)]))
                err=np.asarray(errors);rank=(int(((err[:,0]>5)|(err[:,1]>5)).sum()),float(np.mean(err[:,0]/5+err[:,1]/5)))
                pose_failures=rank[0]
                if args.clearance_aware:rank=(int((np.asarray(arm_depth)>2).sum()),*rank)
                choices.append(dict(x=x,y=y,yaw_deg=yaw,failed_samples=pose_failures,sample_mean_normalized_error=rank[-1],
                                    sample_max_arm_table_depth_mm=max(arm_depth,default=None)))
                if best is None or rank<best[0]:best=rank,xf,choices[-1]
    if best is None:raise ValueError("No placement meets finite table extent")
    _,xf,placement=best
    truth=xf@obj;targets=xf@actual@alignment
    desired_points=landmarks@xf[:3,:3].T+xf[:3,3]
    model=compose_object_scene(base,directory/'ego_g2.xml',safe_pin(next(v for v in e['asset_pins'] if v['path'].replace(chr(92),'/').endswith('/collision.obj'))),truth[0],physics)
    h=hand_frames(model,g2=True);data=mujoco.MjData(model);ik=WristIK(model,data,h,args.clearance_aware);table=model.geom('pickup_table').id
    q_init_old=mujoco.MjData(official);q_init_old.qpos[:]=q_init
    for j in range(model.njnt):
        if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE:
            name=model.joint(j).name;data.joint(name).qpos[:]=q_init_old.joint(name).qpos
    arm_bodies={model.body(f'Link{i}_R').id for i in range(1,8)};robot=set(range(1,model.nbody))-{model.body('ego_object').id}
    vlim=velocity_limits(base/'official_arm_limits.urdf')
    q0=data.qpos.copy();history=[];poses=[];tiperr=[];depth=[];sv=[]
    prev=q0[ik.adr].copy();object_q=model.jnt_qposadr[model.joint('ego_object_free').id]
    for i,t in enumerate(targets):
        finger_pose=np.clip(fingers[i]*signs,ik.lo[7:],ik.hi[7:])
        if i==0:
            prev[:7]=ik.solve(t,prev[:7],ik.lo[:7],ik.hi[:7],max_eval=100);prev[7:]=finger_pose
        lo=ik.lo if i==0 else np.maximum(ik.lo,prev-vlim/30.)
        hi=ik.hi if i==0 else np.minimum(ik.hi,prev+vlim/30.)
        prev=ik.solve(t,prev,lo,hi,desired_points[i],finger_pose,max_eval=65 if i==0 else 28)
        data.qpos[ik.adr]=prev;data.qpos[object_q:object_q+3]=truth[i,:3,3]
        data.qpos[object_q+3:object_q+7]=Rotation.from_matrix(truth[i,:3,:3]).as_quat(scalar_first=True)
        mujoco.mj_forward(model,data);poses.append(h.wrist_pose(data));history.append(prev.copy())
        tiperr.append(np.linalg.norm(h.tip_positions(data)-desired_points[i,:5],axis=1)*1000)
        depth.append(contact_summary(model,data,table,robot,arm_bodies))
        mujoco.mj_jacBody(model,data,ik.jp,ik.jr,h.wrist);sv.append(np.linalg.svd(np.vstack((ik.jp[:,ik.dof[:7]],.1*ik.jr[:,ik.dof[:7]])),compute_uv=False)[-1])
    history=np.stack(history);pos,ori=reach_error(np.stack(poses),targets);depth=np.array(depth);vel=np.diff(history,axis=0)*30
    safe=(pos<=5)&(ori<=5)&(depth[:,0]<=.5)&(depth[:,1]<=2.)
    np.savez_compressed(directory/'arm_hand_reference.npz',source_frames=frames,joint_names=[model.joint(j).name for j in ik.ids],arm_and_fingers=history,
       wrist_targets=targets,wrist_fk=poses,landmarks_target=desired_points,tip_errors_mm=tiperr,collision_mm=depth,object_reference=truth,scene_from_source=xf,
       velocity_limit=vlim,wrist_jacobian_sigma_min=sv)
    # Independent forward simulation: hold the inactive arm and fingers at the official
    # initial posture. The free object receives no target controls, force or gravity aid.
    def simulate():
        dd=mujoco.MjData(model);dd.qpos[:]=q0;dd.qpos[ik.adr]=history[0];mujoco.mj_forward(model,dd)
        joints=model.actuator_trnid[:,0];qaddr=model.jnt_qposadr[joints];desired=q0[qaddr].copy();act=np.array([int(np.flatnonzero(joints==j)[0]) for j in ik.ids])
        total=0;states=[dd.qpos.copy()];wrenches=[];contacts=[];wframes=[h.wrist_pose(dd)]
        obj=model.body('ego_object').id;gobj=model.geom('ego_object_collision').id;hand_shapes={i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith('r_')}
        for i in range(len(frames)-1):
            deadline=int(round((i+1)/(30*model.opt.timestep)));count=deadline-total;saturated=np.zeros(27);max_depth=np.zeros(3);loads=np.zeros(2)
            for tick in range(count):
                command=(1-(tick+1)/count)*history[i]+((tick+1)/count)*history[i+1]
                desired[act]=command;dd.ctrl[:]=desired
                if np.any(dd.xfrc_applied[obj]) or np.any(dd.qfrc_applied[model.jnt_dofadr[model.joint('ego_object_free').id]:]):raise ValueError("Object assistance")
                mujoco.mj_step(model,dd)
                saturated+=np.abs(dd.actuator_force[act])>=model.actuator_forcerange[act,1]-1e-5
                max_depth=np.maximum(max_depth,contact_summary(model,dd,table,robot,arm_bodies))
                for ci,c in enumerate(dd.contact):
                    a,b=map(int,c.geom)
                    if gobj not in (a,b):continue
                    other=a if b==gobj else b
                    force=np.zeros(6);mujoco.mj_contactForce(model,dd,ci,force)
                    if other in hand_shapes:loads[0]+=max(0.,force[0])
                    if other==table:loads[1]+=max(0.,force[0])
            total=deadline;mujoco.mj_kinematics(model,dd);states.append(dd.qpos.copy());wframes.append(h.wrist_pose(dd))
            wrenches.append(saturated/count);contacts.append(np.r_[max_depth,loads/count])
        return np.stack(states),np.stack(wframes),np.stack(wrenches),np.stack(contacts)
    result=simulate();second=simulate()
    for a,b in zip(result,second,strict=True):
        if not np.isfinite(a).all():raise ValueError("Non-finite native replay")
        np.testing.assert_array_equal(a,b)
    qs,wf,sat,cs=result;pd,rd=reach_error(wf,targets)
    np.savez_compressed(directory/'independent_replay.npz',qpos=qs,wrist_fk=wf,actuator_saturation_fraction=sat,contacts=cs)
    d.qpos[:]=q_init;state_fk(official,d)
    end=official.body('arm_r_end_link').id;arm_end=transform(d.xpos[end],d.xmat[end].reshape(3,3))
    offset=np.linalg.inv(arm_end)@native.wrist_pose(d)
    report=dict(asset=file_pin(base/'manifest.json'),initial_state=file_pin(base/'official/initial_state.json'),reference=file_pin(args.manifest),
       input_trace=file_pin(args.trace),native_mujoco=mujoco.__version__,placement_reference="recorded floating-wrist trajectory" if args.screen_recorded_motion else "offline SDK wrist reference",model=dict(original_nu=official.nu,task_nq=model.nq,task_nv=model.nv,task_nu=model.nu,timestep=model.opt.timestep),
       fixed_placement=placement,placement_samples=sample.tolist(),candidates=choices,scene_transform=xf.tolist(),end_to_wrist=offset.tolist(),arm_table_clearance_aware=args.clearance_aware,
       hand_mapping=dict(digit_order=DIGITS_LABELS,axis_dot=dots.tolist(),angle_seed_sign=signs.tolist(),neutral_anchor_error_mm=(1000*np.linalg.norm(native.neutral_anchors-former.neutral_anchors,axis=1)).tolist(),
          old_digit1_kp=float(old.actuator_gainprm[0,0]),native_digit1_kp=float(model.actuator_gainprm[np.flatnonzero(model.actuator_trnid[:,0]==h.joints[0])[0],0]),
          tip_convention='Named distal body origins on G2 follow native Wuji2 tip sites as landmark proxies. One-to-one contact-surface equivalence has not been established.'),
       geometry=dict(frames=len(frames),pose_at_5mm_5deg=int(((pos<=5)&(ori<=5)).sum()),pose_and_geometry=int(safe.sum()),
           first_failure_frame=int(frames[np.flatnonzero(~safe)[0]]) if not safe.all() else None,wrist_pos_rms_mm=float(np.sqrt(np.mean(pos**2))),wrist_orientation_rms_deg=float(np.sqrt(np.mean(ori**2))),
           tip_rms_mm=float(np.sqrt(np.mean(np.square(tiperr)))),maximum_arm_speed_limit_ratio=float(np.max(np.abs(vel[:,:7])/vlim[:7])),
           maximum_finger_speed_limit_ratio=float(np.max(np.abs(vel[:,7:])/vlim[7:])),peak_arm_acceleration_rad_s2=float(np.max(abs(np.diff(vel[:,:7],axis=0)*30))),
           min_joint_margin_rad=float(np.min(np.minimum(history-ik.lo,ik.hi-history))),max_self_table_armtable_penetration_mm=depth.max(0).tolist(),min_scaled_wrist_jacobian_singular_value=float(np.min(sv))),
       dynamic=dict(independent_replays=2,repeat_exact=True,frames=len(qs),wrist_rms_mm=float(np.sqrt(np.mean(pd**2))),wrist_rms_deg=float(np.sqrt(np.mean(rd**2))),
          max_self_table_armtable_penetration_mm=cs[:,:3].max(0).tolist(),right_arm_peak_saturation_fraction=float(sat[:,:7].max()),right_finger_peak_saturation_fraction=float(sat[:,7:].max()),
          peak_object_origin_lift_mm=float(1000*(qs[:,object_q+2]-qs[0,object_q+2]).max()),source_peak_object_origin_lift_mm=float(1000*np.ptp(truth[:,2,3])),
          object_position_rms_mm=float(1000*np.sqrt(np.mean(np.sum((qs[:,object_q:object_q+3]-truth[:,:3,3])**2,axis=1)))),
          hand_loaded_table_unloaded_intervals=int(((cs[:,3]>=.1*physics['mass_kg']*9.81)&(cs[:,4]<.05*physics['mass_kg']*9.81)).sum())),
       scope='Simulator reachability and free simulation only. Official G2 gains, collision masks, body exclusions and finger geometry retained. Limits for speed from corresponding G2 URDF. Fixed base and initial positioning assumed; no proof of hardware feasibility. Official arm initial pose to first IK solution is not replayed.',
       seconds=time.monotonic()-start)
    write_json(directory/'result.json',report);print(report['geometry'],report['dynamic'],flush=True)


DIGITS_LABELS=['thumb','index','middle','ring','little']
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('assets','reference-model','manifest','trace','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--clearance-aware',action='store_true')
    p.add_argument('--screen-recorded-motion',action='store_true',help="Screen a wider fixed-placement grid against the actual recorded wrist motion.")
    run(p.parse_args())

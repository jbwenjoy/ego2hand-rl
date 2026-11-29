"""Batched Warp playback for the whiteboard return and matched friction experiments."""

import newton
import numpy as np
from scipy.spatial.transform import Rotation as R
import warp as wp

from supermimic_research.runtime.compiled_support_geometry import mesh_support_vertices
from supermimic_research.runtime.whiteboard_feedback import _bound as bound


@wp.kernel
def blend_wrist(
    effort: wp.array(dtype=float), base: wp.array(dtype=float), weights: wp.array(dtype=float),
    wrist: wp.array(dtype=int), tape_offset: int, dofs: int,
):
    world, axis = wp.tid()
    k = world * dofs + wrist[axis]
    nominal = base[tape_offset + k]
    effort[k] = nominal + weights[world] * (effort[k] - nominal)


@wp.kernel
def _check_solver_step(
    clock: wp.array(dtype=float), prior: wp.array(dtype=float), contacts: wp.array(dtype=int),
    constraints: wp.array(dtype=int), dt: float, contact_capacity: int, constraint_capacity: int,
    errors: wp.array(dtype=int),
):
    world = wp.tid()
    now = clock[world]
    previous = prior[world]
    if (not wp.isfinite(now) or now <= previous or wp.abs(now - previous - dt) > 1.0e-6
            or contacts[0] >= contact_capacity or constraints[world] >= constraint_capacity):
        errors[world] = 1
    prior[world] = now


@wp.kernel
def sample_elliptic_contacts(
    count: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), roles: wp.array(dtype=int),
    world_ids: wp.array(dtype=int), addresses: wp.array2d(dtype=int), forces: wp.array2d(dtype=float),
    midpoint: wp.array(dtype=wp.vec3), distance: wp.array(dtype=float), axes: wp.array(dtype=wp.mat33),
    xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat),
    obj_body: int, local_workpoint: wp.vec3, board_front: wp.vec3, radius: float,
    limit: int, loads: wp.array2d(dtype=float), penetration: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= count[0]:
        return
    pair = geom[i]
    if pair[0] < 0 or pair[1] < 0:
        return
    first = roles[pair[0]]
    second = roles[pair[1]]
    w = world_ids[i]
    gap = wp.max(0., -distance[i])
    if first == 2 and second == 2:
        wp.atomic_max(penetration,w,1,gap)
    if first != 1 and second != 1:
        return
    partner = second if first == 1 else first
    if partner == 2 or partner == 3 or partner == 4:
        wp.atomic_max(penetration,w,0,gap)
    addr = addresses[i,0]
    if addr < 0 or addr >= limit:
        return
    force = wp.max(0., forces[w,addr])
    if partner == 2:
        wp.atomic_add(loads,w,0,force)
    elif partner == 3:
        wp.atomic_add(loads,w,2,force)
        direction = -1.0 if first == 1 else 1.0
        outward = axes[i][0] * direction
        if wp.dot(outward,board_front) >= 0.965925826:
            raw = xquat[w,obj_body]
            quat = wp.quat(raw[1],raw[2],raw[3],raw[0])
            pos = midpoint[i] + 0.5*distance[i]*outward
            local = wp.quat_rotate_inv(quat,pos-xpos[w,obj_body])
            if wp.length(local-local_workpoint) <= radius:
                wp.atomic_add(loads,w,1,force)


class WhiteboardWarpBatch:
    def __init__(self, env, tape, truth, work_reference, hand_time_constant):
        self.e = e = env
        worlds = env.world_count
        self.tape = tape
        self.truth = truth
        self.origin, self.basis, _, self.xy, self.point = work_reference
        self.r = R.from_matrix(truth[:, :3, :3])
        self.worlds=worlds
        self.db=e.model.body_count//worlds
        self.nd=e.model.joint_dof_count//worlds
        self.sub=e.config.sim.substeps
        self.channels=("joint_target_pos","joint_target_vel","joint_f")
        self.targets=[getattr(e.control,k) for k in self.channels]
        self.buffers=[wp.zeros(self.sub*worlds*self.nd,dtype=wp.float32,device=e.device) for k in self.channels]
        hand=e.scene.layout.hand("right")
        self.palm=hand.palm_frame.body_id
        self.obj=e.scene.objects[0].bodies[0].body_id
        self.os=list(e.scene.objects[0].shapes.ids())
        self.hs=[cell for link in hand.link_geometry for cell in link.shape_ids]
        self.fs=list(e.wuji_work_support_ids)
        self.support=list(e.scene.support.shapes.ids())
        self.face=e.wuji_work_front_normal
        self.radius=e.config.observation.work_face_radius_m
        self.wp=np.asarray(hand.wrist_pos_dof_ids)
        self.wr=np.asarray(hand.wrist_orient_dof_ids)
        self.f=np.asarray(hand.finger_dof_ids)
        self.fq=np.asarray(hand.finger_q_ids)
        self.lo=e.model.joint_limit_lower.numpy()[:self.nd][self.f]
        self.hi=e.model.joint_limit_upper.numpy()[:self.nd][self.f]
        self.wr_index=wp.array(self.wr,dtype=int,device=e.device)
        self.rotation_weight=wp.zeros(worlds,dtype=float,device=e.device)
        self.bw=float(e.model.body_mass.numpy()[self.obj])*9.81
        native=e.solver.mj_model
        shapes=e.solver.mjc_geom_to_newton_shape.numpy()[0]
        model = e.solver.mjw_model
        if int(model.opt.cone) != 1:
            raise ValueError("This contact reader requires the elliptic friction cone")
        if hand_time_constant < 2 * e.sim_dt:
            raise ValueError("Hand contact time constant must cover two physical steps")
        solref = model.geom_solref.numpy().copy()
        solref[:, np.isin(shapes, self.hs), 0] = hand_time_constant
        model.geom_solref.assign(solref)
        friction = model.geom_friction.numpy()
        self.base_friction = np.broadcast_to(friction, (worlds, *friction.shape[1:])).copy()
        model.geom_friction = wp.array(self.base_friction, dtype=model.geom_friction.dtype, device=e.device)
        self.cloud = np.concatenate([
            mesh_support_vertices(native, index) for index, shape in enumerate(shapes)
            if shape in self.os and (native.geom_contype[index] or native.geom_conaffinity[index])
        ])
        d = e.solver.mjw_data
        roles = np.select((np.isin(shapes, self.os), np.isin(shapes, self.hs), np.isin(shapes, self.fs),
                           np.isin(shapes, self.support)), (1, 2, 3, 4))
        self.load_buffer = wp.zeros((worlds, 3), dtype=float, device=e.device)
        self.pen_buffer = wp.zeros((worlds, 2), dtype=float, device=e.device)
        self.previous_time = wp.zeros_like(d.time)
        self.errors = wp.zeros(worlds, dtype=int, device=e.device)
        role_array = wp.array(roles, dtype=int, device=e.device)
        body, = set(int(native.geom_bodyid[index]) for index in range(len(shapes)) if roles[index] == 1)
        self.sensor_args = [
            d.nacon, d.contact.geom, role_array, d.contact.worldid, d.contact.efc_address, d.efc.force,
            d.contact.pos, d.contact.dist, d.contact.frame, d.xpos, d.xquat,
            body, wp.vec3(self.point), wp.vec3(self.face), self.radius, d.njmax, self.load_buffer, self.pen_buffer,
        ]
        object_dofs = list(e.scene.objects[0].root.free_dof_ids)
        if np.any(tape["command_joint_f"][:, object_dofs]):
            raise ValueError("The recorded prior applies force directly to the workpiece")
        self.base=self.tape["command_joint_target_pos"][::self.sub]
        self.raw=self.capture(False)
        self.closed=self.capture(True)

    def friction(self, scales):
        value=self.base_friction.copy()
        value[:,:,0]*=np.asarray(scales,np.float32)[:,None]
        self.e.solver.mjw_model.geom_friction.assign(value)

    def state_fields(self):
        e=self.e
        data=e.solver.mjw_data
        fields={k:getattr(e.state_0,k) for k in ("joint_q","joint_qd","body_q","body_qd")}
        fields.update({k:getattr(data,k) for k in ("qpos","qvel","qacc","qacc_warmstart","time")})
        return fields

    def snapshot(self):
        return {k:arr.numpy().copy() for k,arr in self.state_fields().items()}

    def restore(self, snapshot, mask):
        for k,arr in self.state_fields().items():
            saved=snapshot[k]
            if mask.all():
                arr.assign(saved)
            else:
                live=arr.numpy()
                live.reshape(self.worlds,-1)[mask]=saved.reshape(self.worlds,-1)[mask]
                arr.assign(live)

    def capture(self, closed):
        e=self.e
        a,b=e.state_0,e.state_1
        c=e.control
        n=self.worlds*self.nd
        assert e._step_graph is None and e.solver.update_data_interval==1
        with wp.ScopedCapture(e.device, force_module_load=True) as cap:
            for tick in range(self.sub):
                for out,inp in zip(self.targets,self.buffers):
                    wp.copy(out,inp,src_offset=tick*n,count=n)
                if closed:
                    e.action.wrist.apply_wrist_effort(a,c,c.joint_target_pos)
                    wp.launch(blend_wrist,dim=(self.worlds,3),inputs=[
                        c.joint_f,self.buffers[2],self.rotation_weight,self.wr_index,tick*n,self.nd,
                    ],device=e.device)
                a.clear_forces()
                e.solver.step(a,b,c,e.contacts,e.sim_dt)
                data = e.solver.mjw_data
                wp.launch(_check_solver_step, dim=self.worlds, inputs=[
                    data.time, self.previous_time, data.nacon, data.nefc, e.sim_dt,
                    data.naconmax, data.njmax, self.errors,
                ], device=e.device)
                wp.launch(sample_elliptic_contacts, dim=data.naconmax,
                          inputs=self.sensor_args, device=e.device)
                if e.joint_actuator_limits is not None:
                    e.joint_actuator_limits.enforce_velocity(b)
                    newton.eval_fk(e.model,b.joint_q,b.joint_qd,b)
                a,b=b,a
        assert a is e.state_0
        return cap.graph

    def observe(self):
        transform=self.e.state_0.body_q.numpy().reshape(self.worlds,self.db,7)
        return transform[:,self.palm],transform[:,self.obj]

    def measure(self):
        hand, face, board = self.load_buffer.numpy().T / (self.sub * self.bw)
        return face, hand, board

    def step(self,i,target=None):
        e=self.e
        d=e.solver.mjw_data
        previous=d.time.numpy()
        frames=np.broadcast_to(np.asarray(i,np.int32),(self.worlds,)).copy()
        e.timestep.assign(frames)
        e.episode_step.assign(frames)
        e.command.gather(e.timestep)
        for buffer,key in zip(self.buffers,self.channels):
            tape=self.tape["command_"+key]
            ix=np.minimum(frames[None,:]*self.sub+np.arange(self.sub)[:,None],len(tape)-1)
            values=tape[ix]
            if target is not None and key=="joint_target_pos":
                values=np.broadcast_to(target[None,:,:],(self.sub,self.worlds,self.nd))
            buffer.assign(np.ascontiguousarray(values).ravel())
        self.load_buffer.zero_()
        self.pen_buffer.zero_()
        self.errors.zero_()
        wp.copy(self.previous_time, d.time)
        wp.capture_launch(self.closed if target is not None else self.raw)
        e.termination.evaluate(e.state_0.body_q,e.timestep)
        pose=self.observe()[1]
        errors = np.flatnonzero(self.errors.numpy())
        if errors.size:
            raise ValueError(f"Solver clock or capacity failed in worlds {errors} at frames {i}")
        now=d.time.numpy()
        bad=(~np.isfinite(pose).all(axis=1)) | (abs(now-previous-self.sub*e.sim_dt)>2e-5)
        if bad.any():
            dest=np.flatnonzero(bad)
            raise ValueError(f"Physical clock or finite states failed in worlds {dest} at frame {i}")
        if np.any(d.nacon.numpy()>=d.naconmax) or np.any(d.nefc.numpy()>=d.njmax):
            raise ValueError(f"Contact capacity exceeded at frame {i}")
        return pose,e.termination.terminated.numpy().astype(bool)|e.termination.truncated.numpy().astype(bool)


class FeedbackBatch:
    def __init__(self, batch, settings, onset):
        self.b, self.settings, self.onset = batch, settings, onset
        n=batch.worlds
        self.pz=np.zeros((n,3))
        self.pr=np.zeros_like(self.pz)
        self.pressure=np.zeros(n)

    def reset(self, slots):
        self.pz[slots]=0
        self.pr[slots]=0
        self.pressure[slots]=0

    def target(self,frames,prev,board):
        b,onset=self.b,self.onset
        nw=b.worlds
        frames=np.broadcast_to(np.asarray(frames,np.int32),(nw,))
        if np.all(frames<onset):
            return None
        pz,pr,pressure=self.pz,self.pr,self.pressure
        palm,item=b.observe()
        finger_pose=b.e.state_0.joint_q.numpy().reshape(nw,-1)[:,b.fq]
        if np.any((frames < 0) | (frames >= len(b.base))):
            raise ValueError("Requested source frame lies outside the recorded prior")
        target = b.base[frames].copy()
        weights = np.zeros(nw, dtype=np.float32)
        for w, frame in enumerate(frames):
            c = self.settings
            if frame>=c.get("turn_time",154) and c.get("return_override"):
                c={**c,**c["return_override"]}
            get=c.get
            finger=target[w,b.f].reshape(5,4)
            if get("spread",0.):
                ease=np.clip((frame+1-get("open_start",32))/8.,0.,1.)
                finger[2:,1]+=ease*np.asarray(get("spread_vector"))*get("spread")
                finger[2:,[0,2,3]]-=ease*np.asarray(get("open_curl")).reshape(3,1)
            if get("soft_grip",0.) and frame>=get("soft_start",50):
                ease=np.clip((frame+1-get("soft_start",50))/10.,0.,1.)
                f_act=finger_pose[w,:8].reshape(2,4)
                finger[:2]+=ease*get("soft_grip")*(f_act-finger[:2])
            target[w,b.f]=np.clip(finger.ravel(),b.lo,b.hi)
            if frame<get("onset",onset):
                continue
            if get("track_rotation", True):
                weights[w] = get("effort_blend", 1.)
            ori=R.from_quat(item[w,3:])
            error=get("pos",0.)*(b.truth[frame+1,:3,3]-item[w,:3])
            angular=get("rot",0.)*(b.r[frame+1]*ori.inv()).as_rotvec()
            if frame>=get("press_start",onset):
                normal=b.basis[:,2]
                point=item[w,:3]+ori.apply(b.point)
                coords=(point-b.origin)@b.basis
                turning=frame>=get("turn_time",154)
                lead=get("turn_lead",0) if turning and get("turn_lead",0) else get("lead",1)
                gain=get("work_tangent",0.)*(get("turn_gain",1.) if turning else 1.)
                xy=b.xy[min(frame+max(1,lead),len(b.xy)-1)]
                tangent=bound(gain*((xy-coords[:2])@b.basis[:,:2].T),.055)
                if get("direct_tangent",0.):
                    relative=(palm[w,:3]-target[w,b.wp])@b.basis[:,:2]
                    tangent+=get("direct_tangent")*(relative@b.basis[:,:2].T)
                error+=tangent
                error -= normal*np.clip(get("work_normal",0.)*(coords[2]-get("work_clearance",0.)),-.015,.04)
                load = board[w] if get("normal_measure",1)==2 else prev[w]
                goal=get("return_load",0.) if turning and get("return_load",0.) else get("target_load",.65)
                pressure[w]=np.clip(pressure[w]+get("contact",0.)*(goal-load)*.002,-.009,.03)
                error -= normal*(pressure[w]+get("plane_bias",0.))
                if get("face_align",0.):
                    desired=R.from_quat(b.tape["body_q"][min(frame+1,len(b.base)),b.obj,3:])
                    mismatch=(desired*ori.inv()).as_rotvec()
                    angular+=get("face_align",0.)*(mismatch-normal*(mismatch@normal))
                if get("rock",0.):
                    world=ori.apply(b.cloud)
                    height=world@normal
                    low=np.exp(-(height-height.min())/.0015)
                    lever=ori.apply(b.point)-np.average(world,weights=low,axis=0)
                    angular+=bound(-get("rock")*np.cross(lever,normal),.26)
                if get("direct_normal",0.):
                    error+=normal*get("direct_normal")*float((palm[w,:3]-target[w,b.wp])@normal)
                    error-=normal*np.clip(get("force_p",0.)*(goal-load),-.015,.015)
            pz[w]+=bound(bound(error,.065)-pz[w],get("work_slew", .004))
            pr[w]+=bound(bound(angular,.37)-pr[w],.039)
            target[w,b.wp]+=pz[w]
            target[w,b.wr]=(R.from_rotvec(pr[w])*R.from_rotvec(target[w,b.wr])).as_rotvec()
        b.rotation_weight.assign(weights)
        return target

"""Optional substep flight recorder for investigating a rejected producer transition."""
import numpy as np
import warp as wp

from supermimic_research.strict_json import write_json


class DeviceCapture:
    def __init__(self,env,lane):
        self.env,self.lane,self.buffers=env,lane,{}
        self.substeps=env.config.sim.substeps
        self.original=env.solver.step
        self.tick=0

    def copy(self,name,source):
        source=source.flatten()
        worlds=self.env.world_count if self.lane is not None else 1
        width=source.size//worlds
        assert width*worlds==source.size
        if name not in self.buffers:
            self.buffers[name]=wp.empty(self.substeps*width,dtype=source.dtype,device=source.device)
        wp.copy(self.buffers[name],source,dest_offset=self.tick*width,src_offset=(self.lane or 0)*width,count=width)

    def step(self,s0,s1,control,contacts,dt):
        data=self.env.solver.mjw_data
        for name in ("joint_q","joint_qd","body_q","body_qd"):
            self.copy("before_"+name,getattr(s0,name))
        for name in ("joint_target_pos","joint_target_vel","joint_f"):
            self.copy(name,getattr(control,name))
        self.copy("before_warmstart",data.qacc_warmstart)
        self.original(s0,s1,control,contacts,dt)
        for name in ("joint_q","joint_qd","body_q","body_qd"):
            self.copy("after_"+name,getattr(s1,name))
        for name in ("qpos","qvel","qacc","qacc_warmstart","qacc_smooth","qfrc_smooth","qfrc_constraint","qfrc_actuator"):
            if hasattr(data,name):self.copy(name,getattr(data,name))
        self.tick+=1

    def install(self):
        # Allocate all output arrays before graph capture.
        e=self.env
        d=e.solver.mjw_data
        for prefix,state in (("before_",e.state_0),("after_",e.state_1)):
            for name in ("joint_q","joint_qd","body_q","body_qd"):
                self.copy(prefix+name,getattr(state,name))
        for k in ("joint_target_pos","joint_target_vel","joint_f"):self.copy(k,getattr(e.control,k))
        self.copy("before_warmstart",d.qacc_warmstart)
        for k in ("qpos","qvel","qacc","qacc_warmstart","qacc_smooth","qfrc_smooth","qfrc_constraint","qfrc_actuator"):
            if hasattr(d,k):self.copy(k,getattr(d,k))
        e.solver.step=self.step
        e._step_graph=None
        try:e.capture_step()
        finally:e.solver.step=self.original
        assert self.tick==self.substeps

    def snapshot(self):
        return {k:b.numpy().reshape(self.substeps,-1) for k,b in self.buffers.items()}


@wp.kernel
def _save_contacts(tick:int, worlds:int, limit:int, nacon:wp.array(dtype=int),
                   world:wp.array(dtype=int), geom:wp.array(dtype=wp.vec2i),
                   dist:wp.array(dtype=float), pos:wp.array(dtype=wp.vec3), frame:wp.array(dtype=wp.mat33),
                   counts:wp.array2d(dtype=int), ids:wp.array3d(dtype=wp.vec2i),
                   gaps:wp.array3d(dtype=float), points:wp.array3d(dtype=wp.vec3), normals:wp.array3d(dtype=wp.vec3)):
    i=wp.tid()
    if i<nacon[0]:
        w=world[i]
        if w>=0 and w<worlds:
            j=wp.atomic_add(counts,tick,w,1)
            if j<limit:
                ids[tick,w,j]=geom[i]
                gaps[tick,w,j]=dist[i]
                points[tick,w,j]=pos[i]
                normals[tick,w,j]=wp.vec3(frame[i][0,0],frame[i][0,1],frame[i][0,2])


class ContactCapture(DeviceCapture):
    """Keep one complete control window on the device; read it only on rejection."""

    def __init__(self,env,limit=64):
        super().__init__(env,None)
        self.limit=limit
        layout=(self.substeps,env.world_count,limit)
        self.counts=wp.zeros(layout[:2],dtype=int,device=env.device)
        self.contacts={k:wp.empty(layout,dtype=d,device=env.device)
                       for k,d in (("geom_ids",wp.vec2i),("signed_distance_m",float),("position",wp.vec3),("normal",wp.vec3))}

    def step(self,s0,s1,control,contacts,dt):
        tick=self.tick
        if tick==0:self.counts.zero_()
        super().step(s0,s1,control,contacts,dt)
        d=self.env.solver.mjw_data
        wp.launch(_save_contacts,dim=d.naconmax,device=self.env.device,
                  inputs=[tick,self.env.world_count,self.limit,d.nacon,d.contact.worldid,d.contact.geom,
                          d.contact.dist,d.contact.pos,d.contact.frame,self.counts,
                          self.contacts["geom_ids"],self.contacts["signed_distance_m"],
                          self.contacts["position"],self.contacts["normal"]])

    def save(self,directory,lanes):
        worlds=self.env.world_count
        arrays={k:b.numpy().reshape(self.substeps,worlds,-1)[:,lanes].copy() for k,b in self.buffers.items()}
        counts=self.counts.numpy()[:,lanes]
        arrays["contact_counts"]=counts
        valid=np.arange(self.limit)<counts[:,:,None]
        # Pack present entries only. Inactive slots are uninitialized or from an earlier step.
        tick_idx,lane_idx,slot=np.nonzero(valid)
        arrays["contact_substep"]=tick_idx
        arrays["contact_lane"]=lanes[lane_idx]
        for name,buf in self.contacts.items():
            arrays["contact_"+name]=buf.numpy()[tick_idx,lanes[lane_idx],slot]
        np.savez_compressed(directory/"substeps.npz",**arrays)
        model=self.env.solver.mj_model
        write_json(directory/"layout.json",dict(local_world_indices=lanes.tolist(),substeps=self.substeps,
            dt_s=self.env.sim_dt,contact_limit_per_world_per_tick=self.limit,
            omitted_contacts=int(np.maximum(counts-self.limit,0).sum()),
            geometry_names=[model.geom(i).name for i in range(model.ngeom)],
            joint_names=[model.joint(i).name for i in range(model.njnt)],
            definitions="State arrays [substep, selected world, flattened coordinates]. before_* precede solver; after_* precede joint velocity clamp. Packed native mjw contacts at solve time."))


def install_failure_capture(joined):
    captures=[]
    for shard in joined.shards:
        if not shard.env.device.is_cuda or shard.env._step_graph is None:
            raise ValueError("Substep flight recording requires a captured CUDA training shard")
        capture=ContactCapture(shard.env)
        capture.install()
        captures.append(capture)

    def save(directory,bad_worlds):
        start=0
        for i,cap in enumerate(captures):
            end=start+cap.env.world_count
            selected=np.asarray(bad_worlds,dtype=int)
            selected=selected[(selected>=start)&(selected<end)]
            if selected.size:
                out=directory/f"shard_{i}";out.mkdir()
                write_json(out/"worlds.json",dict(global_bad_worlds=selected.tolist(),global_shard_offset=start,
                    detailed_global_worlds=selected[:8].tolist(),detail_cap=8))
                cap.save(out,selected[:8]-start)
            start=end
    return save



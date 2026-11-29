"""Isolated unassisted table response with the compiled training-backend carton mesh."""
import argparse
from pathlib import Path
import numpy as np
import newton
from scipy.spatial.transform import Rotation
import warp as wp

from probe_flash_wuji_replay import rebuilt
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def trial(args, ms, height):
    env=rebuilt(args.parquet,args.checkpoint,True)
    solver=env.solver
    m=solver.mj_model
    obj=env.scene.objects[0]
    body=obj.bodies[0].body_id
    go,=[s for s in obj.shapes.ids() if env.model.shape_flags.numpy()[s] & int(newton.ShapeFlags.COLLIDE_SHAPES)]
    table,=env.scene.support.shapes.ids()
    mapping=solver.mjc_geom_to_newton_shape.numpy()[0]
    geoms=[int(np.flatnonzero(mapping==s)[0]) for s in (go,table)]
    native=solver.mjw_model.geom_solref.numpy().copy()
    original=native[0,geoms].copy()
    if ms:
        native[0,geoms]=[ms/1000,1.]
        solver.mjw_model.geom_solref.assign(native)
        m.geom_solref[geoms]=[ms/1000,1.]
    mesh=env.model.shape_source[go]
    transform=env.model.shape_transform.numpy()[go]
    local=Rotation.from_quat(transform[3:]).apply(np.asarray(mesh.vertices)*env.model.shape_scale.numpy()[go])+transform[:3]
    def bottom(state):
        pose=state.body_q.numpy()[body]
        return float((local @ Rotation.from_quat(pose[3:]).as_matrix()[2]+pose[2]).min())
    s0,s1=env.state_0,env.state_1
    h=env.scene.layout.hand("right")
    q=s0.joint_q.numpy()
    q[list(obj.root.free_q_ids)[2]]+=height-bottom(s0)
    q[h.wrist_pos_q_ids[0]]+=.8
    s0.joint_q.assign(q)
    s0.joint_qd.zero_()
    newton.eval_fk(env.model,s0.joint_q,s0.joint_qd,s0)
    initial=bottom(s0)
    if abs(initial-height)>1e-6:
        raise ValueError("Unexpected initial clearance")
    targets=np.array(env.scene.robot_reference.joint_target[0])
    ctrl=env.control.joint_target_pos.numpy()
    ctrl[:]=0
    ctrl[:len(targets)]=targets
    ctrl[h.wrist_pos_dof_ids[0]]+=.8
    env.control.joint_target_pos.assign(ctrl)
    rows=[]
    dt=env.sim_dt
    for _ in range(round(.8/dt)):
        s0.clear_forces()
        env.control.joint_f.zero_()
        solver.step(s0,s1,env.control,env.contacts,dt)
        solver.update_contacts(env.contacts,s1)
        ct=env.contacts
        n=int(ct.rigid_contact_count.numpy()[0])
        first,second=ct.rigid_contact_shape0.numpy()[:n],ct.rigid_contact_shape1.numpy()[:n]
        box=(first==go)|(second==go)
        table_box=box & ((first==table)|(second==table))
        if (box & ~table_box).any():
            raise ValueError("External hand contact in passive fixture")
        f=ct.force.numpy()[:n,:3][table_box]
        normal=ct.rigid_contact_normal.numpy()[:n][table_box]
        load=float(np.maximum(-(f*normal).sum(1),0.).sum())
        rows.append([bottom(s1),load])
        s0,s1=s1,s0
    values=np.asarray(rows)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite passive trial")
    return dict(contact_time_ms=ms,drop_m=height,initial_gap_mm=1000*initial,original_solref=original.tolist(),
        used_solref=solver.mjw_model.geom_solref.numpy()[0,geoms].tolist(),solimp=m.geom_solimp[geoms].tolist(),
        worst_geometric_penetration_mm=max(0.,-1000*values[:,0].min()),last_quarter_mean_gap_mm=1000*values[-300:,0].mean(),
        last_quarter_mean_support_bodyweights=values[-300:,1].mean()/(env.model.body_mass.numpy()[body]*9.81)),values


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parquet","checkpoint","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    wp.set_device("cpu")
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for ms in (0,6,12):
        for height in (0.,.05):
            item,trace=trial(args,ms,height)
            np.save(args.out/f"gap_load_{ms}ms_{int(height*1000)}mm.npy",trace)
            rows.append(item)
            write_json(args.out/"report.json",dict(tool=file_pin(__file__),parquet=file_pin(args.parquet),
                checkpoint=file_pin(args.checkpoint),columns=["lowest_box_vertex_z_m","table_normal_load_N"],rows=rows))
            print(ms,height,item["worst_geometric_penetration_mm"],flush=True)

"""Frozen toothpaste misses: solver-native world wrenches, poses and same-model bridge."""
import json
from pathlib import Path
from unittest.mock import patch
import mujoco
import mujoco_warp as mjw
import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
import compare_deodorant_depth_table as sim
from match_cards_backends import compile_table
from select_scan_minimax import sha,write
from supermimic_research.runtime.compiled_support_geometry import object_support_parts,mesh_support_vertices

ROOT=Path("runs/critical_enriched_v1")
RES=ROOT/"reserve"
OUT=Path("runs/toothpaste_wrench_v1")
read=lambda p:json.loads(p.read_bytes())
OID="G09_3"
OPT=["timestep","iterations","ls_iterations","tolerance","ls_tolerance","cone","integrator","solver","ccd_iterations","ccd_tolerance","enableflags","disableflags","impratio","gravity","noslip_iterations"]


def record(m,d,b,adr,pose,table,parts,wrenches=None):
    # xpos/xipos and contact.pos are from collision detection in this step;
    # qpos contains the integrated end-of-step pose.
    contacts=[]
    total=np.zeros(3)
    for i,c in enumerate(d.contact):
        pair=list(map(int,c.geom))
        if table not in pair or not any(g in parts for g in pair):continue
        g=next(g for g in pair if g in parts);sgn=1 if pair[1]==g else -1
        if wrenches is None:
            f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
        else:f=wrenches[i]
        basis=c.frame.reshape(3,3).T
        force=sgn*basis@f[:3];tau=np.cross(c.pos-d.xipos[b],force)+sgn*basis@f[3:]
        total+=tau
        contacts.append(dict(part=parts.index(g),point_local_mm=((c.pos-d.xpos[b])@d.xmat[b].reshape(3,3)*1000).tolist(),
             offset_com_world_mm=((c.pos-d.xipos[b])*1000).tolist(),load=float(f[0]),force=force.tolist(),torque=tau.tolist(),depth_mm=float(-1000*c.dist)))
    p=d.qpos[adr:adr+7].copy();rot=R.from_quat(p[[4,5,6,3]])
    dof=int(m.jnt_dofadr[m.body_jntadr[b]])
    generalized=d.qfrc_constraint[dof:dof+6]
    independent=d.xmat[b].reshape(3,3)@generalized[3:]-np.cross(d.xipos[b]-d.xpos[b],generalized[:3])
    return dict(torque_constraint_Nm=independent.tolist(),step_pose=p.tolist(),deg=float(np.rad2deg((rot*R.from_quat(pose[3:]).inv()).magnitude())),
                torque=total.tolist(),contacts=contacts)


def optconfig(m,b):
    dof=m.jnt_dofadr[m.body_jntadr[b]]
    return dict(opt={k:np.asarray(getattr(m.opt,k)).tolist() for k in OPT},meaninertia=m.stat.meaninertia,
                mass=m.body_mass[b],ipos=m.body_ipos[b].tolist(),inertia=m.body_inertia[b].tolist(),damping=m.dof_damping[dof:dof+6].tolist(),
                armature=m.dof_armature[dof:dof+6].tolist(),frictionloss=m.dof_frictionloss[dof:dof+6].tolist())


def device_wrenches(wm,wd):
    count=int(wd.nacon.numpy()[0])
    if not count:return []
    force=wp.zeros(count,dtype=wp.spatial_vector)
    mjw.contact_force(wm,wd,wp.array(np.arange(count),dtype=wp.int32),False,force)
    return force.numpy()


def mini(m,pose,warp=False):
    d=mujoco.MjData(m);d.qpos[:]=pose[[0,1,2,6,3,4,5]];mujoco.mj_forward(m,d)
    if warp:
        wm=mjw.put_model(m);wd=mjw.put_data(m,d,nworld=1)
    out=[]
    for _ in range(240):
        if warp:
            mjw.step(wm,wd);mjw.get_data_into(d,m,wd)
        else:mujoco.mj_step(m,d)
        out.append(record(m,d,1,0,pose,0,list(range(1,m.ngeom)),device_wrenches(wm,wd) if warp else None))
    return out


def train(pq,row,native,enable_multi=False):
    pose=np.array(row["pose"]);coef=np.array(row["coeff"]);orig=sim.rebuilt
    out=[];attrs={}
    def build(*args,**kwargs):
        env=orig(*args,**kwargs);solver=env.solver;m=solver.mj_model
        if enable_multi:
            bit=int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
            solver.mjw_model.opt.disableflags=int(solver.mjw_model.opt.disableflags) & ~bit
            m.opt.disableflags=int(m.opt.disableflags) & ~bit
        ids=set(env.scene.objects[0].shapes.ids());tableid,=env.scene.support.shapes.ids()
        mapping=solver.mjc_geom_to_newton_shape.numpy()[0]
        parts=[i for i,s in enumerate(mapping) if s in ids and (m.geom_contype[i] or m.geom_conaffinity[i])]
        table,=np.flatnonzero(mapping==tableid);b=int(m.geom_bodyid[parts[0]])
        errors=[]
        for g,cloud in enumerate(object_support_parts(env),1):
            pts=mesh_support_vertices(native,g)
            errors.append(1000*max(cKDTree(pts).query(cloud)[0].max(),cKDTree(cloud).query(pts)[0].max()))
        assert max(errors)<.001
        attrs.update(optconfig(m,b));attrs.update(training_dt=env.sim_dt,active_multiccd=not bool(int(solver.mjw_model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)),graph_errors_mm=errors,
            solref=m.geom_solref[parts].tolist(),friction=m.geom_friction[parts].tolist(),geom_margin=m.geom_margin[parts].tolist(),
            warp_meaninertia=solver.mjw_model.stat.meaninertia.numpy().tolist())
        adr=int(m.jnt_qposadr[m.body_jntadr[b]]);cache=mujoco.MjData(m);original=solver.step
        def capture(*a,**kw):
            val=original(*a,**kw);mjw.get_data_into(cache,m,solver.mjw_data)
            out.append(record(m,cache,b,adr,pose,table,parts,device_wrenches(solver.mjw_model,solver.mjw_data)))
            return val
        solver.step=capture
        return env
    with patch.object(sim,"rebuilt",build):
        metrics=sim.passive(pq,coef,6,pose=np.array(row["source_pose"]),align=True,verify_support="box",compiled_support=True)
    np.testing.assert_allclose(metrics["peak_rotation_deg"],max(r["deg"] for r in out),atol=.001)
    return out,attrs


def main():
    wp.set_device("cpu");OUT.mkdir(parents=True,exist_ok=True)
    store=RES/"assets"/OID;hashes=read(store/"compiled.json")
    paths=[store/k for k in hashes];assert all(sha(p)==hashes[p.name] for p in paths)
    hull=trimesh.load_mesh(ROOT/"source/models"/OID/"cleaned_mesh_10000.obj",process=True).convex_hull
    summary={}
    for r in read(RES/"outcomes.json"):
        if r["object"]!=OID or not r["admit"] or r["stable"]:continue
        ph=r["phase"];p=np.array(r["pose"]);coef=np.array(r["coeff"])
        pq,=(RES/"replay"/r["sequence"].replace("/","_")/OID/"flash").rglob("data.parquet")
        m=compile_table(paths,hull,coef)
        a=mini(m,p);b,opts=train(pq,r,m)
        traces={"native":a,"training":b}
        def save():
            peaks={k:max(x["deg"] for x in v) for k,v in traces.items()}
            write(OUT/(ph+".json"),dict(traces=traces,training=opts,native=optconfig(m,1),peaks=peaks,input=r))
            print(ph,peaks,flush=True)
        np.testing.assert_allclose([max(x["deg"] for x in a),max(x["deg"] for x in b)],[r["exact"]["deg"],r["actual"][1]],atol=.002)
        save()
        traces["mini_warp"]=mini(m,p,True)
        control=compile_table(paths,hull,coef)
        control.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        traces["native_single"]=mini(control,p)
        traces["mini_warp_single"]=mini(control,p,True)
        traces["training_multi"],_=train(pq,r,m,True)
        save()

if __name__=="__main__":main()



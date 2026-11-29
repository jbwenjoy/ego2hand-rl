"""Test if the original spoon scan itself enters the reset hand, without convexifying the spoon."""
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

from supermimic_research.assets.proximity import SurfaceQuery
from supermimic_research.strict_json import write_json


def inside_depth(model, geom, local):
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE:
        radius, half_length = model.geom_size[geom, :2]
        delta = local.copy()
        delta[:,2] -= np.clip(delta[:,2],-half_length,half_length)
        return radius - np.linalg.norm(delta,axis=1)
    if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError(model.geom(geom).name)
    idx = model.geom_dataid[geom]
    start = model.mesh_vertadr[idx]
    v = model.mesh_vert[start:start+model.mesh_vertnum[idx]]
    bounds = ((local >= v.min(0)) & (local <= v.max(0))).all(1)
    depth = np.full(len(local),-np.inf)
    planes = ConvexHull(v).equations
    for batch in np.array_split(np.flatnonzero(bounds),max(1,int(bounds.sum()/128)+1)):
        if len(batch):
            depth[batch] = -np.max(local[batch]@planes[:,:3].T + planes[:,3],axis=1)
    return depth


def triangle_clearance_bound(model, geom, local, faces):
    # Every triangle lies inside its centroid sphere. Distance to a convex solid
    # is 1-Lipschitz. A box or any outward-facing supporting plane gives a lower
    # bound on that distance, so a positive sphere clearance excludes overlap.
    triangles=local[faces]
    center=triangles.mean(axis=1)
    radius=np.linalg.norm(triangles-center[:,None],axis=2).max(1)
    if model.geom_type[geom]==mujoco.mjtGeom.mjGEOM_CAPSULE:
        distance=-inside_depth(model,geom,center)
    else:
        idx=model.geom_dataid[geom]
        start=model.mesh_vertadr[idx]
        verts=model.mesh_vert[start:start+model.mesh_vertnum[idx]]
        distance=np.linalg.norm(np.maximum(0,np.maximum(verts.min(0)-center,center-verts.max(0))),axis=1)
        near=np.flatnonzero(distance-radius<.02)
        planes=ConvexHull(verts).equations
        for i in range(0,len(near),128):
            batch=near[i:i+128]
            plane_sep=(center[batch]@planes[:,:3].T+planes[:,3]).max(1)
            distance[batch]=np.maximum(distance[batch],plane_sep)
    return float((distance-radius).min())


def winding_at_center(triangles):
    a,b,c=triangles.transpose(1,0,2)
    na,nb,nc=(np.linalg.norm(v,axis=1) for v in (a,b,c))
    dot=lambda x,y:np.einsum("ij,ij->i",x,y)
    omega=2*np.arctan2(dot(a,np.cross(b,c)),na*nb*nc+dot(a,b)*nc+dot(b,c)*na+dot(c,a)*nb)
    return float(omega.sum()/(4*np.pi))


def run(root):
    prefix=root/"runs/multiskill_relation_pilot_v1/spoon"
    src=root/"runs/multiskill_intake_v1/spoon_development_prefix"
    out=root/"runs/multiskill_spoon_support_v1"
    m=mujoco.MjModel.from_binary_path(str(prefix/"kinematics.mjb"))
    d=mujoco.MjData(m)
    with np.load(prefix/"kinematics.npz") as k, np.load(out/"direct/trace.npz") as tr:
        q=tr["joint_q"][0]
        np.testing.assert_allclose(q[:3],k["target_wrist"][0,:3,3],atol=2e-7,rtol=0)
        np.testing.assert_allclose(Rotation.from_quat(q[3:7]).as_matrix(),k["target_wrist"][0,:3,:3],atol=3e-7,rtol=0)
        np.testing.assert_allclose(q[7:27],k["target_finger_q"][0],atol=2e-7,rtol=0)
        d.qpos[:3]=q[:3]
        d.qpos[3:7]=q[[6,3,4,5]]
        d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]]=q[7:27]
    mujoco.mj_kinematics(m,d)
    mesh=trimesh.load_mesh(src/"spoon_m.obj",process=False)
    with np.load(src/"poses.npz") as a:
        pose=a["world_from_carton"][0]; human=a["world_right_hand21"][0]
    vertices=mesh.vertices@pose[:3,:3].T+pose[:3,3]
    rows=[]
    for i in range(m.ngeom):
        if not m.geom(i).name.startswith("right_") or not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        local=(vertices-d.geom_xpos[i])@d.geom_xmat[i].reshape(3,3)
        depth=inside_depth(m,i,local)
        ix=np.argmax(depth)
        rows.append(dict(geom=m.geom(i).name,n_scan_vertices_inside=int((depth>1e-8).sum()),
                         deepest_scan_vertex_mm=float(max(0.,depth[ix])*1000),vertex_id=int(ix) if depth[ix]>0 else None,
                         surface_clearance_lower_bound_mm=1000*triangle_clearance_bound(m,i,local,mesh.faces),
                         scan_winding_at_geom_origin=winding_at_center(local[mesh.faces])))
    tips=[m.site(f"right_finger{i}_tip").id for i in range(1,6)]
    query=SurfaceQuery(mesh.vertices,mesh.faces)
    def dist(points):
        return (1000*query.nearest((points-pose[:3,3])@pose[:3,:3])[1]).tolist()
    r=dict(scope="Original spoon surface against compiled preprocessing hand solids at actual reset coordinates. Positive triangle lower bounds certify surface clearance; winding distinguishes a geom inside the scan.",
           certified_overlapping_geoms=[x for x in rows if x["n_scan_vertices_inside"]],all_contact_geoms=rows,
           human_tip_to_scan_mm=dist(human[[4,8,12,16,20]]),robot_tip_site_to_scan_mm=dist(d.site_xpos[tips]))
    write_json(out/"overlap.json",r)
    print(r["certified_overlapping_geoms"],r["human_tip_to_scan_mm"])


if __name__=="__main__":
    run(Path(__file__).resolve().parents[1])

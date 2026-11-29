"""Select a single reusable collision asset by worst-case passive rocking, without Ego poses."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path("runs/scan_minimax_v1")
MODELS = Path("runs/sdk_hand12_data_audit_v1/source/models")
OBJECTS = ("G19_3","G09_1","G21_2")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")


def clip(mesh, axis, origin):
    v,f,_ = trimesh.intersections.slice_faces_plane(mesh.vertices,mesh.faces,axis,origin)
    return trimesh.Trimesh(vertices=v,faces=f,process=True)


def candidates(mesh):
    hull=mesh.convex_hull
    long,wide,thin=hull.principal_inertia_vectors
    def divide(part,axis):
        proj=hull.vertices@axis
        mid=axis*(proj.min()+proj.max())/2
        return [clip(part,sgn*axis,mid) for sgn in (-1,1)]
    quadrants=lambda part:[q.convex_hull for h in divide(part,wide) for q in divide(h,thin)]
    ends=divide(mesh,long)
    return {"single":[hull],"cross4":quadrants(mesh),
            "end0":[ends[1].convex_hull,*quadrants(ends[0])],
            "end1":[ends[0].convex_hull,*quadrants(ends[1])]}


def sample(hull,com):
    # A horizontal supporting triangle can balance gravity if the COM projection lies inside it.
    valid=[]
    for tri,n,area in zip(hull.triangles,hull.face_normals,hull.area_faces):
        sides=np.roll(tri,-1,axis=0)-tri
        margins=np.cross(sides,com-tri)@n/np.linalg.norm(sides,axis=1)
        if margins.min()>=-1e-9:
            valid.append((float(area),n))
    normals=[]
    for area,n in sorted(valid,key=lambda t:-t[0]):
        if all(n@other<np.cos(np.deg2rad(12)) for other in normals):
            normals.append(n)
        if len(normals)==8: break
    if not normals: raise ValueError("No static support face")
    poses=[]
    for n in normals:
        base=Rotation.from_matrix(trimesh.geometry.align_vectors(n,[0.,0.,-1.])[:3,:3])
        for tilt in ([0,0,0],[2,0,0],[-2,0,0],[0,2,0],[0,-2,0]):
            poses.append(Rotation.from_rotvec(np.deg2rad(tilt))*base)
    return poses


def model_for(paths,hull):
    normalized=hull.moment_inertia*.15/hull.volume
    def numbers(a):return " ".join(str(float(i)) for i in a)
    inertia=numbers([*np.diag(normalized),normalized[0,1],normalized[0,2],normalized[1,2]])
    assets="".join(f'<mesh name="p{i}" file="{path.resolve().as_posix()}"/>' for i,path in enumerate(paths))
    geoms="".join(f'<geom type="mesh" mesh="p{i}"/>' for i in range(len(paths)))
    xml=f"""<mujoco><option timestep="0.0008333333333333334"/><asset>{assets}</asset>
    <default><geom friction="0.7 .005 .0001" solref=".006 1" solimp=".9 .95 .001 .5 2"/></default>
    <worldbody><geom type="box" size=".72 .72 .72" pos="0 0 -.72"/><body><freejoint/>
    <inertial pos="{numbers(hull.center_mass)}" mass=".15" fullinertia="{inertia}"/>{geoms}</body></worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def evaluate(model,rot,vertices):
    d=mujoco.MjData(model)
    d.qpos[:3]=[0,0,-rot.apply(vertices)[:,2].min()]
    d.qpos[3:7]=rot.as_quat()[[3,0,1,2]]
    pos=d.qpos[:3].copy(); quat=d.qpos[3:7].copy()
    drift=angle=0.
    for _ in range(400):
        mujoco.mj_step(model,d)
        drift=max(drift,float(np.linalg.norm(d.qpos[:3]-pos)*1000))
        angle=max(angle,float(np.rad2deg(2*np.arccos(np.clip(abs(quat@d.qpos[3:7]),0,1)))))
    return [drift,angle]


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    rule=dict(selector_sha256=sha(Path(__file__)),objects=OBJECTS,development=OBJECTS[0],validation=OBJECTS[1:],
              validation_subject=3,windows="first and last 6 intervals, detached >=30 mm and source peak <=5 mm/5 deg; if window fails check contiguous endpoint up to 6 intervals, minimum 3; flag shortened and simulate full 0.2s",
              decision="per-object max over synthetic poses of max(peak_mm/5, peak_deg/5), then fewer parts",default_policy="keep previous until validated on both phases")
    frozen=ROOT/"protocol.json"
    if frozen.exists() and json.loads(frozen.read_bytes())!=json.loads(json.dumps(rule)):raise RuntimeError("protocol changed")
    write(frozen,rule)
    for oid in OBJECTS:
        folder=ROOT/oid;folder.mkdir(exist_ok=True)
        path=MODELS/oid/"cleaned_mesh_10000.obj"
        mesh=trimesh.load_mesh(path,process=True); hull=mesh.convex_hull
        poses=sample(hull,hull.center_mass)
        results={}
        for name,parts in candidates(mesh).items():
            dest=folder/name;dest.mkdir(exist_ok=True)
            paths=[]
            for i,part in enumerate(parts):
                file=dest/f"p{i}.obj";part.export(file);paths.append(file)
            model=model_for(paths,hull)
            trials=[evaluate(model,r,hull.vertices) for r in poses]
            results[name]=dict(worst=float(np.max(trials)/5),parts=len(parts),trials=trials,hashes={p.name:sha(p) for p in paths})
        best=min(results,key=lambda k:(results[k]["worst"],results[k]["parts"]))
        write(folder/"selection.json",dict(scan_sha256=sha(path),protocol_sha256=sha(frozen),com=hull.center_mass.tolist(),
              quats_xyzw=[r.as_quat().tolist() for r in poses],scores=results,selected=best))
        print(oid,len(poses),best,{k:round(v["worst"],3) for k,v in results.items()},flush=True)


if __name__=="__main__":main()

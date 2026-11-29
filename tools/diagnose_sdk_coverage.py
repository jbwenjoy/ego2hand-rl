"""Compare object rotation before the first measurable hand load with the human source."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import trimesh


def support_footprint(folder, rotation, position):
    direct=read(next(folder.rglob("export.json")))
    geom=next(folder.rglob("collision.obj"))
    vertices=rotation.apply(trimesh.load_mesh(geom,process=False).vertices)+position
    com=rotation.apply(direct["physics"]["com_body_m"])+position
    result=[]
    for band in (.5,1.,2.):
        close=vertices[vertices[:,2]<=vertices[:,2].min()+band/1000,:2]
        xy=np.unique(close,axis=0)
        if len(xy)>2 and np.linalg.matrix_rank(xy-xy.mean(0))==2:
            hull=ConvexHull(xy)
            boundary=xy[hull.vertices]
            inside=bool(np.all(hull.equations[:,:2]@com[:2]+hull.equations[:,2]<=1e-12))
        else:
            boundary=xy
            inside=False
        segments=np.roll(boundary,-1,axis=0)-boundary
        length_squared=np.square(segments).sum(axis=1)
        fractions=np.divide(((com[:2]-boundary)*segments).sum(axis=1),length_squared,
                            out=np.zeros(len(segments)),where=length_squared>0)
        nearest=boundary+np.clip(fractions,0,1)[:,None]*segments
        gap=0. if inside else float(np.min(np.linalg.norm(nearest-com[:2],axis=1))*1000)
        result.append(dict(height_band_mm=band,vertices=len(xy),com_outside_distance_mm=gap))
    return result


def read(path):
    return json.loads(path.read_bytes())


def diagnose(coverage):
    rows=[]
    for record in read(coverage)["rows"]:
        score=Path(record["score"]["path"])
        if not score.is_file() and str(record["score"]["path"]).startswith("/mnt/d/"):
            score=Path("D:/"+record["score"]["path"][7:])
        folder=Path("runs/sdk_shared_cohort_table_v2/training")/record["sequence"].replace("/","_")
        with np.load(next(folder.rglob("reference_inputs.npz"))) as ref, np.load(score.with_name("actor.npz")) as trace:
            p=ref["object_body_position"][:,0]
            source=Rotation.from_quat(ref["object_body_wxyz"][:,0],scalar_first=True)
            bodies=trace["body_q"]
            ids=np.flatnonzero(np.linalg.norm(bodies[0,:,:3]-p[0],axis=1)<2.e-6)
            idx,=[i for i in ids if (Rotation.from_quat(bodies[0,i,3:]).inv()*source[0]).magnitude()<1.e-5]
            obj=bodies[:,idx]
            simulated=Rotation.from_quat(obj[:,3:])
            hand_load=trace["substep_contacts"][:,0]
            touch=np.flatnonzero(hand_load>.01)
            end=int(touch[0]//40) if len(touch) else len(obj)-1
            rows.append(dict(sequence=record["sequence"],object=record["object"],
                         simulation_intervals=len(obj)-1,
                         first_hand_load_above_0p01N=int(touch[0]) if len(touch) else None,
                         free_intervals=end,peak_hand_load_N=float(hand_load.max()),
                         simulated_free_rotation_deg=float(np.rad2deg((simulated[0].inv()*simulated[end]).magnitude())),
                         source_free_rotation_deg=float(np.rad2deg((source[0].inv()*source[end]).magnitude())),
                         simulated_free_height_change_mm=float((obj[end,2]-obj[0,2])*1000),
                         initial_twist=trace["body_qd"][0,idx].tolist(),
                         initial_base_footprint=support_footprint(folder,source[0],p[0]),
                         source_free_height_change_mm=float((p[end,2]-p[0,2])*1000),score=record["score"]))
    coverage.with_name("before_hand_contact.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage",type=Path)
    diagnose(parser.parse_args().coverage)

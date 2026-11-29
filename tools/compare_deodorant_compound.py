"""Factor compound contacts and shape detail using identical object-local cuts."""
import json
import shutil
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import warp as wp
from compare_deodorant_contact_manifold import BASE, OUT
from compare_deodorant_depth_table import passive


def split(source, directory):
    mesh = trimesh.load_mesh(source, process=False)
    urdf = directory/"object.urdf"
    tree = ET.parse(urdf)
    link = tree.find("link")
    original = link.find("collision")
    link.remove(original)
    total = 0.
    for i,(x,z) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
        vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
        for normal in ([x,0,0],[0,0,z]):
            vertices, faces, _ = trimesh.intersections.slice_faces_plane(vertices, faces, np.asarray(normal), np.zeros(3))
        part = trimesh.Trimesh(vertices=vertices,faces=faces,process=True).convex_hull
        total += part.volume
        file = directory/f"part_{i}.obj"
        part.export(file)
        spec = deepcopy(original)
        spec.find("geometry/mesh").set("filename",file.name)
        link.append(spec)
    tree.write(urdf)
    return total / mesh.convex_hull.volume


def main():
    wp.set_device("cpu")
    for previous in sorted(BASE.glob("subject*/results.json")):
        source = json.loads(previous.read_bytes())
        subject = previous.parent.name
        output = OUT/"compound"/subject
        parquet, = previous.parent.rglob("data.parquet")
        ref = np.load(parquet.with_name("reference_inputs.npz"))
        summary = {}
        for mode in ("split_hull","split_scan"):
            flash = output/mode/"flash"
            shutil.copytree(previous.parent/"flash",flash,dirs_exist_ok=True)
            assets=flash/"assets/object_assets/hocap/G19_3"
            mesh = assets/"collision.obj" if mode=="split_hull" else Path("runs/sdk_hand12_data_audit_v1/source/models/G19_3/cleaned_mesh_10000.obj")
            ratio=split(mesh,assets)
            if mode=="split_hull": assert abs(1-ratio)<1e-5
            variant, = flash.rglob("data.parquet")
            summary[mode]={}
            for phase,row in source["windows"].items():
                i=list(ref["frames"]).index(row["frames"][0])
                pose=np.r_[ref["object_body_position"][i,0],ref["object_body_wxyz"][i,0,[1,2,3,0]]]
                trace=[]
                sim=passive(variant,np.array(source["coeff"]),6,dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose,trace=trace,verify_support="box")
                counts=[sum(np.array(t["loads_N"])>.01) for t in trace]
                assert sim["fixture"]["object_collision_count"] == 4
                sim.update(loaded_count_histogram=np.bincount(counts).tolist(), retained_hull_volume=ratio,
                           stationary=sim["peak_drift_mm"]<=5 and sim["peak_rotation_deg"]<=5)
                summary[mode][phase]=sim
                if subject.startswith("subject_1_") and phase=="before":
                    sim["original_10_intervals"] = passive(variant,np.array(source["coeff"]),10,
                        dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose)
                print(subject,mode,phase,sim,flush=True)
        (output/"comparison.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()


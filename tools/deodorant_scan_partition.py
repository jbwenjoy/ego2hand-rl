"""Freeze four convex parts from scan alone, then compare matched no-hand replays."""
import json
import shutil
from pathlib import Path
from copy import deepcopy
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import warp as wp
from compare_deodorant_contact_manifold import BASE, OUT
from compare_deodorant_depth_table import passive

SCAN = Path("runs/sdk_hand12_data_audit_v1/source/models/G19_3/cleaned_mesh_10000.obj")
DEST = Path("runs/deodorant_scan_partition_v1")


def build_parts():
    mesh = trimesh.load_mesh(SCAN, process=True)
    # Principal axes of the whole hull give stable candidate orientations. Cuts
    # use the current part's projected extents, independent of vertex density.
    axes = mesh.convex_hull.principal_inertia_vectors
    pieces = [mesh]
    history = []
    for _ in range(3):
        candidates = []
        for i,part in enumerate(pieces):
            volume = part.convex_hull.volume
            for axis in axes:
                projection = part.vertices @ axis
                for fraction in (.25,.5,.75):
                    offset = projection.min()+fraction*np.ptp(projection)
                    children=[]
                    for sign in (-1,1):
                        v,f,_ = trimesh.intersections.slice_faces_plane(part.vertices,part.faces,sign*axis,axis*offset)
                        child=trimesh.Trimesh(vertices=v,faces=f,process=True)
                        children.append(child)
                    vols=[child.convex_hull.volume for child in children]
                    if min(vols)>=.05*volume:
                        candidates.append((volume-sum(vols), i, children,axis,offset))
        gain,i,children,axis,offset=max(candidates,key=lambda c:c[0])
        pieces[i:i+1]=children
        history.append(dict(part=i,normal=axis.tolist(),offset_m=offset,gain_m3=gain))
    root=DEST/"frozen"
    root.mkdir(parents=True,exist_ok=True)
    for i,p in enumerate(pieces):
        p.convex_hull.export(root/f"part_{i}.obj")
    (root/"rule.json").write_text(json.dumps(history,indent=2))
    return root


def run(frozen, dest, comparisons, part_count):
    wp.set_device("cpu")
    for p in sorted(BASE.glob("subject*/results.json")):
        study=json.loads(p.read_bytes())
        folder=dest/p.parent.name
        flash=folder/"auto"/"flash"
        shutil.copytree(p.parent/"flash",flash,dirs_exist_ok=True)
        urdf,=flash.rglob("object.urdf")
        xml=ET.parse(urdf); link=xml.find("link"); original=link.find("collision");link.remove(original)
        for file in sorted(frozen.glob("part_*.obj")):
            shutil.copyfile(file,urdf.parent/file.name)
            collision=deepcopy(original);collision.find("geometry/mesh").set("filename",file.name);link.append(collision)
        xml.write(urdf)
        summary={}
        for phase,row in study["windows"].items():
            choices={"auto":flash}
            if comparisons and not p.parent.name.startswith("subject_1"):
                choices.update(single=p.parent/"flash",four=OUT/"compound"/p.parent.name/"split_hull"/"flash")
            summary[phase]={}
            for mode,directory in choices.items():
                parquet,=directory.rglob("data.parquet"); ref=np.load(parquet.with_name("reference_inputs.npz"))
                i=list(ref["frames"]).index(row["frames"][0]);pose=np.r_[ref["object_body_position"][i,0],ref["object_body_wxyz"][i,0,[1,2,3,0]]]
                trace=[]
                sim=passive(parquet,np.array(study["coeff"]),6,dz=row["depth_touch"]["reset_dz_mm"]/1000,pose=pose,trace=trace,verify_support="box")
                assert sim["fixture"]["object_collision_count"]==(part_count if mode=="auto" else (1 if mode=="single" else 4))
                summary[phase][mode]=sim
                (folder/f"{phase}_{mode}.json").write_text(json.dumps(trace))
        (folder/"metrics.json").write_text(json.dumps(summary,indent=2))
        print(p.parent.name,flush=True)


if __name__=="__main__":
    run(build_parts(), DEST, True, 4)


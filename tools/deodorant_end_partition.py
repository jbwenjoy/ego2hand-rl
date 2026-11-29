"""Split the more recessed end of an elongated scan and preserve the other end."""
import json
import numpy as np
import trimesh
from deodorant_scan_partition import SCAN,DEST,run
from measure_deodorant_bottom import lower_surface


def clip(mesh, axis, point):
    v,f,_=trimesh.intersections.slice_faces_plane(mesh.vertices,mesh.faces,axis,point)
    return trimesh.Trimesh(vertices=v,faces=f,process=True)


def make():
    mesh=trimesh.load_mesh(SCAN,process=True); hull=mesh.convex_hull
    longitudinal,*cross=hull.principal_inertia_vectors
    projections=hull.vertices@longitudinal
    mid=longitudinal*(projections.min()+projections.max())/2
    metrics=[]
    for sign in (-1,1):
        xyz=np.column_stack([*cross,sign*longitudinal])
        hv=hull.vertices@xyz;sv=mesh.vertices@xyz
        x,y=[np.linspace(hv[:,k].min(),hv[:,k].max(),101)[1:-1] for k in [0,1]]
        h=lower_surface(hv[hull.faces],x,y);s=lower_surface(sv[mesh.faces],x,y)
        near=(h<hv[:,2].min()+.05*np.ptp(projections))&np.isfinite(s)
        metrics.append(float(np.percentile(s[near]-h[near],95)))
    # For sign +1 the low surface is at the negative-axis end.
    end=longitudinal if np.argmax(metrics)==0 else -longitudinal
    keep=clip(mesh,-end,mid);split=clip(mesh,end,mid)
    pieces=[keep]
    for a,b in [(-1,-1),(-1,1),(1,-1),(1,1)]:
        part=split
        for axis,direction in zip(cross,(a,b)):
            u=hull.vertices@axis
            origin=axis*(u.max()+u.min())/2
            part=clip(part,direction*axis,origin)
        pieces.append(part)
    folder=DEST/"end_rule"/"frozen";folder.mkdir(parents=True,exist_ok=True)
    for i,p in enumerate(pieces):p.convex_hull.export(folder/f"part_{i}.obj")
    (folder/"rule.json").write_text(json.dumps(dict(end_recess_p95_m=metrics,split_end_axis=end.tolist()),indent=2))
    return folder


if __name__=="__main__":
    run(make(),DEST/"end_rule",False,5)

"""Sample the scan and frozen collision hull from below along the measured table normal."""
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

BASE = Path("runs/deodorant_table_validation_v1")
OUT = Path("runs/deodorant_contact_manifold_v1")


def lower_surface(triangles, x, y):
    height = np.full((len(y),len(x)), np.inf)
    for a,b,c in triangles:
        low, high = np.min([a,b,c],axis=0), np.max([a,b,c],axis=0)
        xs = slice(x.searchsorted(low[0]),x.searchsorted(high[0],side="right"))
        ys = slice(y.searchsorted(low[1]),y.searchsorted(high[1],side="right"))
        if xs.start == xs.stop or ys.start == ys.stop:
            continue
        u, v = b-a, c-a
        det = u[0]*v[1]-u[1]*v[0]
        if abs(det) < 1e-12:
            continue
        dx,dy = np.meshgrid(x[xs]-a[0],y[ys]-a[1])
        s,t = (dx*v[1]-dy*v[0])/det,(dy*u[0]-dx*u[1])/det
        inside = (s>=0)&(t>=0)&(s+t<=1)
        z = np.where(inside,a[2]+s*u[2]+t*v[2],np.inf)
        height[ys,xs] = np.minimum(height[ys,xs],z)
    return height


def main():
    rows = []
    scan = trimesh.load_mesh("runs/sdk_hand12_data_audit_v1/source/models/G19_3/cleaned_mesh_10000.obj",process=False)
    for record in sorted(BASE.glob("subject*/results.json")):
        study = json.loads(record.read_bytes())
        hull = trimesh.load_mesh(next(record.parent.rglob("collision.obj")),process=False)
        n=np.r_[-np.array(study["coeff"])[:2],1.]
        n/=np.linalg.norm(n)
        v=np.cross(n,[1,0,0]);v/=np.linalg.norm(v)
        basis=np.column_stack((np.cross(v,n),v,n))
        ref=np.load(next(record.parent.rglob("reference_inputs.npz")))
        for phase,window in study["windows"].items():
            i=list(ref["frames"]).index(window["frames"][0])
            transform=Rotation.from_quat(ref["object_body_wxyz"][i,0,[1,2,3,0]]).as_matrix().T @ basis
            hv=hull.vertices @ transform*1000
            sv=scan.vertices @ transform*1000
            x,y=[np.arange(np.floor(hv[:,k].min()),np.ceil(hv[:,k].max()),.5)+.25 for k in (0,1)]
            h=lower_surface(hv[hull.faces],x,y)
            s=lower_surface(sv[scan.faces],x,y)
            valid=np.isfinite(s)&np.isfinite(h)
            row=dict(sequence=study["sequence"],phase=phase,lowest_vertex_delta_mm=float(sv[:,2].min()-hv[:,2].min()))
            for name,area in (("bottom_3mm",h<hv[:,2].min()+3),("first_1mm",h<hv[:,2].min()+1)):
                mask=area&valid
                delta=s[mask]-h[mask]
                row[name]=dict(rays=int(mask.sum()),coverage=float(mask.sum()/area.sum()),median_mm=float(np.median(delta)),
                               p95_mm=float(np.percentile(delta,95)),max_mm=float(delta.max()))
            rows.append(row)
    (OUT/"bottom.json").write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()

"""Scan-only coverage screen with paired original poses and an independent synthetic audit."""
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from scipy.spatial import Delaunay
from select_scan_minimax import ROOT,MODELS,OBJECTS,model_for,sha,sample,write

OUT=Path("runs/scan_coverage_v1")
RADII=(1.,2.,4.,6.)
N_DIRECTIONS=8
REFINE=12


def rollout(m,r,vertices):
    d=mujoco.MjData(m)
    d.qpos[2]=-r.apply(vertices)[:,2].min()
    d.qpos[3:]=r.as_quat()[[3,0,1,2]]
    p=d.qpos[:3].copy();q=d.qpos[3:].copy()
    states=[]
    for _ in range(400):
        mujoco.mj_step(m,d)
        states.append(d.qpos.copy())
    states=np.array(states)
    drift=np.linalg.norm(states[:,:3]-p,axis=1)*1000
    angle=np.rad2deg(2*np.arccos(np.clip(np.abs(states[:,3:]@q),0,1)))
    return [float(drift[:240].max()),float(angle[:240].max()),float(drift.max()),float(angle.max())]


def key(point):
    return tuple(map(float,np.round(point,8)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(script=sha(Path(__file__)),radii=RADII,directions=N_DIRECTIONS,refine=REFINE,
        audit="32 area-uniform independent disk poses per support, seed 8471+face; nearest support direction classification; 240 and 400 substeps")
    write(OUT/"protocol.json",protocol)
    locks=json.loads((ROOT/"locked_assets.json").read_bytes())
    for oid in OBJECTS:
        manifest=ROOT/oid/"selection.json";assert sha(manifest)==locks[oid]
        selected=json.loads(manifest.read_bytes());name=selected["selected"]
        files=[]
        for k,h in selected["scores"][name]["hashes"].items():
            p=ROOT/oid/name/k;assert sha(p)==h;files.append(p)
        mesh=MODELS/oid/"cleaned_mesh_10000.obj";assert sha(mesh)==selected["scan_sha256"]
        hull=trimesh.load_mesh(mesh,process=True).convex_hull
        model=model_for(files,hull)
        old=sample(hull,hull.center_mass)
        rows=[];timing={};stored={}
        for face,base in enumerate(old[::5]):
            def run(point,stage):
                point=key(point)
                if stage!="audit" and (face,point) in stored:return
                start=perf_counter()
                r=Rotation.from_rotvec(np.deg2rad([*point,0]))*base
                metrics=rollout(model,r,hull.vertices)
                timing[stage]=timing.get(stage,0.)+perf_counter()-start
                row=dict(face=face,xy=point,stage=stage,down=r.inv().apply([0,0,-1]).tolist(),metrics=metrics)
                rows.append(row)
                if stage!="audit":stored[face,point]=row
            for pt in ((0,0),(2,0),(-2,0),(0,2),(0,-2)):run(pt,"original")
            for radius in RADII:
                for angle in np.arange(N_DIRECTIONS)*2*np.pi/N_DIRECTIONS:
                    run(radius*np.array([np.cos(angle),np.sin(angle)]),"rings")
            pts=np.array([pt for f,pt in stored if f==face])
            tri=Delaunay(pts); edges=set()
            for a,b,c in tri.simplices:
                edges.update(tuple(sorted(v)) for v in [(a,b),(b,c),(c,a)])
            priorities=[]
            for i,j in sorted(edges):
                va,vb=[max(stored[face,key(pts[k])]["metrics"][2:])/5 for k in [i,j]]
                priorities.append((abs(va-vb)/np.linalg.norm(pts[i]-pts[j]),i,j))
            for _,i,j in sorted(priorities,reverse=True)[:REFINE]:run((pts[i]+pts[j])/2,"refine")
            rng=np.random.default_rng(8471+face)
            for _ in range(32):
                radius=6*np.sqrt(rng.random());a=rng.uniform(0,2*np.pi);run(radius*np.array([np.cos(a),np.sin(a)]),"audit")
        hist=[x["metrics"][2:] for x in rows if x["stage"]=="original"]
        np.testing.assert_allclose(hist,selected["scores"][name]["trials"],atol=.0001)
        write(OUT/(oid+".json"),dict(asset=name,rows=rows,timing=timing))
        print(oid,timing,flush=True)


if __name__=="__main__":main()


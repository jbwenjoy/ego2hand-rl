"""Find two sustained palm-relative grasp poses around an airborne change in digit proximity."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from supermimic_research.strict_json import write_json


def screen(folder, extra_meshes=None, output=None):
    meshes = {}
    paths=list((folder/"taco_meshes").glob("*_cm.obj"))
    if extra_meshes is not None:
        paths.extend(extra_meshes.glob("*_cm.obj"))
    for path in paths:
        mesh = trimesh.load_mesh(path, process=False)
        mesh.apply_scale(.01)
        meshes[path.stem.split("_")[0]] = (mesh.convex_hull, cKDTree(mesh.vertices))
    models = {}
    def separated(tool, target, poses, targets, first, last):
        if (tool, target) not in models:
            spec = mujoco.MjSpec()
            for name, ident in (("tool", tool), ("target", target)):
                hull = meshes[ident][0]
                spec.add_mesh(name=name, uservert=hull.vertices.ravel(), userface=hull.faces.ravel())
                body = spec.worldbody.add_body(name=name)
                body.add_freejoint()
                body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, mass=.15)
            model = spec.compile()
            models[tool, target] = model, mujoco.MjData(model)
        model, data = models[tool, target]
        for i in range(first, last+1):
            for offset, pose in ((0, poses[i]), (7, targets[i])):
                data.qpos[offset:offset+3] = pose[:3, 3]
                data.qpos[offset+3:offset+7] = Rotation.from_matrix(pose[:3,:3]).as_quat(scalar_first=True)
            mujoco.mj_kinematics(model, data)
            if mujoco.mj_geomDistance(model, data, 0, 1, .02, None) <= .01:
                return False
        return True
    def member(z, path):
        return np.load(io.BytesIO(z.read(path)), allow_pickle=False)
    rows = json.loads((folder/"free_tool_proposals.json").read_bytes())["rows"]
    seen = 0
    candidates = []
    with ZipFile(folder/"Hand_Poses_3D.zip") as hz, ZipFile(folder/"Object_Poses.zip") as oz:
        for row in rows:
            tool, target, seq = row["object_id"], row["target_id"], row["sequence"]
            if tool not in meshes or target not in meshes:
                continue
            seen += 1
            h = member(hz, f"Hand_Poses_3D/{seq}/hand_joints.npy")
            o = member(oz, f"Object_Poses/{seq}/tool_{tool}.npy")
            t = member(oz, f"Object_Poses/{seq}/target_{target}.npy")
            vertices, tree = meshes[tool]
            local = (h-o[:,None,None,:3,3])@o[:,None,:3,:3]
            tips = tree.query(local[:,1,[4,8,12,16,20]])[0]
            left = tree.query(local[:,0])[0].min(1)
            bottom = (o[:,2,:3]@vertices.vertices.T).min(1)+o[:,2,3]
            valid = (bottom > np.median(bottom[:3])+.015) & (left>.035) & (tips.min(1)<.015)
            palm = h[:,1,[0,1,5,9,13,17]].astype(float)
            center = palm.mean(1)
            cloud = palm-center[:,None]
            u, _, vt = np.linalg.svd(cloud[0].T@cloud)
            v = vt.transpose(0,2,1).copy()
            v[:,:,2] *= np.linalg.det(v@u.transpose(0,2,1))[:,None]
            basis = v@u.transpose(0,2,1)
            rot = Rotation.from_matrix(basis.transpose(0,2,1)@o[:,:3,:3])
            pos = np.einsum("tji,tj->ti", basis, o[:,:3,3]-center)
            starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid,6).all(1))
            if len(starts)<2:
                continue
            stable = np.ones(len(starts), bool)
            for step in range(1,6):
                stable &= (np.linalg.norm(pos[starts+step]-pos[starts],axis=1)<=.005)
                stable &= (np.rad2deg((rot[starts].inv()*rot[starts+step]).magnitude())<=5)
            anchors = starts[stable]
            motion = np.rad2deg((rot[:-1].inv()*rot[1:]).magnitude())
            for i in anchors:
                for j in anchors[(anchors>=i+10)&(anchors<=i+65)]:
                    if not valid[i:j+6].all() or motion[i:j+5].max()>22:
                        continue
                    a,b = np.median(tips[i:i+6],0),np.median(tips[j:j+6],0)
                    gain,loss = (a>=.018)&(b<=.010), (b>=.018)&(a<=.010)
                    angle = float(np.rad2deg((rot[i].inv()*rot[j]).magnitude()))
                    shift = float(1000*np.linalg.norm(pos[j]-pos[i]))
                    if not (gain.any() and loss.any() and (angle>=15 or shift>=8)):
                        continue
                    if separated(tool,target,o,t,i,j+5):
                        candidates.append(dict(sequence=seq,tool=tool,target=target,
                            anchors=[[int(i),int(i+5)],[int(j),int(j+5)]],angle_deg=angle,
                            shift_mm=shift,gain=np.flatnonzero(gain).tolist(),loss=np.flatnonzero(loss).tolist()))
                        break
                else:
                    continue
                break
    write_json(output or folder/"stable_exchange_screen.json",dict(sequences_with_local_mesh_pairs=seen,
               scope="First qualifying pair per sequence; nearest-vertex proxy, awaiting raw video and exact mesh distances.",
               candidates=candidates))
    print(seen,len(candidates))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-meshes",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.extra_meshes and not args.output:
        parser.error("Give the expanded asset cohort a separate output file")
    screen(Path(__file__).resolve().parents[1]/"runs/multiskill_intake_v1",args.extra_meshes,args.output)

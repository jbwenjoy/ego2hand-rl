"""Diagnose the TACO development spoon on a fixed plane with alternative rigid-body models."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from supermimic_research.strict_json import write_json
from supermimic_research.assets.mesh import longitudinal_convex_parts


def closest_stable_pose(hull, transform, com):
    # A supporting hull triangle can hold a body if the projected COM is inside it.
    normals = hull.face_normals
    tri = hull.triangles
    projected = com - normals * ((com - tri[:, 0]) * normals).sum(1)[:, None]
    bary = trimesh.triangles.points_to_barycentric(tri, projected)
    stable = np.flatnonzero((bary >= -1e-8).all(1))
    world = normals[stable] @ transform[:3, :3].T
    k = np.argmin(world[:, 2])
    delta, _ = Rotation.align_vectors([[0., 0., -1.]], [world[k]])
    dest = transform.copy()
    dest[:3, :3] = delta.as_matrix() @ transform[:3, :3]
    dest[2, 3] += (hull.vertices @ transform[2, :3]).min() - (hull.vertices @ dest[2, :3]).min()
    return dest


def simulate(colliders, inertia_mesh, initial, table_z):
    spec = mujoco.MjSpec()
    spec.option.timestep = 1/1200
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 100
    spec.option.impratio = 20.
    physical = inertia_mesh.copy()
    physical.density = .15 / physical.volume
    J = physical.moment_inertia
    b = spec.worldbody.add_body(name="spoon", explicitinertial=True, mass=.15, ipos=physical.center_mass,
                               fullinertia=J[[0,1,2,0,0,1], [0,1,2,1,2,2]],
                               pos=initial[:3,3], quat=Rotation.from_matrix(initial[:3,:3]).as_quat(scalar_first=True))
    b.add_freejoint()
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0,0,table_z], size=[1,1,.02])
    for i, hull in enumerate(colliders):
        name = f"spoon_{i}"
        spec.add_mesh(name=name, uservert=hull.vertices.ravel(), userface=hull.faces.ravel())
        b.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name)
        spec.add_pair(geomname1=name, geomname2="table", condim=3, solref=[.006,1.],
                      solimp=[.9,.95,.001,.5,2], friction=[.7,.7,.005,.0001,.0001])
    m = spec.compile()
    d = mujoco.MjData(m)
    np.testing.assert_allclose(m.body_mass[1], .15, atol=1e-9)
    np.testing.assert_allclose(m.body_ipos[1], physical.center_mass, atol=1e-9)
    samples = [d.qpos.copy()]
    for _ in range(15):
        mujoco.mj_step(m, d, nstep=40)
        samples.append(d.qpos.copy())
    samples = np.stack(samples)
    rot = Rotation.from_quat(samples[:,3:], scalar_first=True)
    return dict(rotation_deg=np.rad2deg((rot[0].inv()*rot).magnitude()).tolist(),
                translation_mm=(1000*np.linalg.norm(samples[:,:3]-samples[0,:3],axis=1)).tolist())


def run(root):
    source = root/"runs/multiskill_intake_v1"
    dest = root/"runs/multiskill_spoon_support_v1"
    dest.mkdir(exist_ok=True)
    mesh = trimesh.load_mesh(source/"spoon_development_prefix/spoon_m.obj", process=False)
    hull = mesh.convex_hull
    with np.load(source/"spoon_development_prefix/poses.npz") as z:
        initial = z["world_from_carton"][0].astype(float)
    table_z = float((mesh.vertices @ initial[2,:3]).min() + initial[2,3])
    adjusted = closest_stable_pose(hull,initial,mesh.center_mass)
    split = longitudinal_convex_parts(mesh, 12)
    for pose in (initial, adjusted):
        expected = (mesh.vertices @ pose[2,:3]).min()
        np.testing.assert_allclose(min((h.vertices @ pose[2,:3]).min() for h in split),expected,atol=1e-8)
    scope = "Native MuJoCo object-only diagnostic. Fixed horizontal plane, 150 g, same initial XY, zero initial twist. Closest stable orientation is a diagnostic counterfactual."
    rows = {}
    for pose_name, pose in (("source",initial),("nearest_stable",adjusted)):
        for shape, geoms in (("hull",[hull]),("twelve_parts",split)):
            for mass, body in (("uniform_hull",hull),("uniform_scan",mesh)):
                rows[f"{pose_name}_{shape}_{mass}"] = simulate(geoms,body,pose,table_z)
    json_source = json.loads((source/"spoon_development_prefix/source.json").read_bytes())
    with ZipFile(source/"Object_Poses.zip") as z:
        plate_pos = np.load(io.BytesIO(z.read(f'Object_Poses/{json_source["sequence"]}/target_020.npy')))[0]
    plate = trimesh.load_mesh(source/"taco_meshes/020_cm.obj",process=False)
    xyz = plate.vertices*.01 @ plate_pos[:3,:3].T + plate_pos[:3,3]
    normal = np.linalg.eigh(np.cov(xyz.T))[1][:,0]
    angle = Rotation.from_matrix(adjusted[:3,:3] @ initial[:3,:3].T).magnitude()
    result = dict(scope=scope, source_pose=initial.tolist(), nearest_stable_pose=adjusted.tolist(),
                  orientation_change_deg=float(np.rad2deg(angle)), source_table_height_m=table_z,
                  plate_bottom_minus_spoon_bottom_mm=float(1000*(xyz[:,2].min()-table_z)),
                  plate_thin_axis_tilt_deg=float(np.rad2deg(np.arccos(abs(normal[2])))),
                  hull_to_scan_volume_ratio=float(hull.volume/mesh.volume),
                  hull_to_scan_com_distance_mm=float(1000*np.linalg.norm(hull.center_mass-mesh.center_mass)),
                  cases=rows)
    write_json(dest/"geometry.json",result)
    print(result["orientation_change_deg"], {k:round(v["rotation_deg"][-1],2) for k,v in rows.items()})


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1])

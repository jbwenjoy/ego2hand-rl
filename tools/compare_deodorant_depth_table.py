"""Development comparison of fixed HO-Cap depth planes and passive object dynamics."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation
import warp as wp
import yaml

from audit_hocap_carton_support import backproject, fit_table
from probe_flash_wuji_replay import rebuilt

RUNS = Path("runs")
DATA = RUNS / "sdk_hand12_data_audit_v1/source"
OUTPUT = RUNS / "deodorant_table_depth_v1"
CAMERAS = ("105322251564", "043422252387")


def estimate(sequence, frames):
    meta = yaml.safe_load((DATA / sequence / "meta.yaml").read_bytes())
    calibration = DATA / "calibration"
    maps = yaml.safe_load((calibration / "extrinsics" / meta["extrinsics"]).read_bytes())["extrinsics"]

    def matrix(key):
        return np.vstack((np.reshape(maps[key], (3, 4)), [0, 0, 0, 1]))

    views, rows = [], []
    for camera in CAMERAS:
        planes = []
        intrinsics = yaml.safe_load((calibration / "intrinsics" / (camera + ".yaml")).read_bytes())["color"]
        transform = np.linalg.solve(matrix("tag_1"), matrix(camera))
        for frame in frames:
            directory = DATA / sequence / camera
            with np.load(directory / f"label_{frame:06}.npz") as label:
                background = ~binary_dilation(label["seg_mask"] != 0, iterations=4)
            points = backproject(directory / f"depth_{frame:06}.png", intrinsics, transform, background)
            plane, stats = fit_table(points)
            inliers = abs(points[:, 2] - points[:, :2] @ plane[:2] - plane[2]) < .006
            span = np.ptp(np.quantile(points[inliers, :2], [.05, .95], axis=0), axis=0)
            if stats["inliers"] < 800 or min(span) <= .18:
                raise ValueError(f"Insufficient spatial support in {camera} frame {frame}")
            planes.append(plane)
            rows.append(dict(camera=camera, frame=frame, **stats))
        views.append(np.median(planes, axis=0))
    return np.median(views, axis=0), rows


def depth_scene(parquet, coef, destination):
    import shutil
    flash = next(p for p in parquet.parents if p.name == "flash")
    shutil.copytree(flash, destination, dirs_exist_ok=True)
    variant = destination / parquet.relative_to(flash)
    manifest = variant.with_name("export.json")
    info = json.loads(manifest.read_bytes())
    n = np.r_[-coef[:2], 1.]
    n /= np.linalg.norm(n)
    q = np.array([-n[1], n[0], 0., 1.+n[2]])
    q /= np.linalg.norm(q)
    center = np.array([0.,0.,coef[2]]) - .72*n
    stage, = destination.rglob("*support.usda")
    old = stage.read_text()
    start = old.index("(", old.index("xformOp:translate = "))
    tail = old.index(")", start) + 1
    stage.write_text(old[:start] + str(tuple(map(float,center))) + old[tail:])
    info["physics"].update(table=dict(unit_normal=n.tolist(),z_intercept_m=coef[2],basis="masked background depth"),
                           support_shape_quat_xyzw=q.tolist(),support_shape_center_m=center.tolist())
    from supermimic_research.artifacts import file_pin
    stage.write_text(stage.read_text().replace("    uniform token[]", "    quatd xformOp:orient = " +
                    str(tuple(map(float,q[[3,0,1,2]]))) + "\n    uniform token[]").replace('["xformOp:translate"]','["xformOp:translate","xformOp:orient"]'))
    for key,value in list(info.items()):
        if isinstance(value,dict) and str(value.get("path","")).endswith(".usda"):
            info[key] = file_pin(stage)
    info["physics"]["support_source_scope"] = "Fixed masked-depth table in tag-1 world"
    manifest.write_text(json.dumps(info,indent=2))
    return variant


def passive(parquet, coef, count, dz=0., pose=None, align=False, trace=None, verify_support=None, compiled_support=False):
    import newton
    env = rebuilt(parquet, RUNS / "sdk_shared_recovery_v1/train/checkpoints/policy_1255680.safetensors",
                  True, sim_profile="supermimic_research.runtime.phase2_contact.Hand12Carton6Config")
    obj = env.scene.objects[0]
    body = obj.bodies[0].body_id
    table, = env.scene.support.shapes.ids()
    shapes = [s for s in obj.shapes.ids() if env.model.shape_flags.numpy()[s] & int(newton.ShapeFlags.COLLIDE_SHAPES)]
    clouds = []
    for shape in shapes:
        xf = env.model.shape_transform.numpy()[shape]
        clouds.append(Rotation.from_quat(xf[3:]).apply(env.model.shape_source[shape].vertices * env.model.shape_scale.numpy()[shape]) + xf[:3])
    if compiled_support:
        from supermimic_research.runtime.compiled_support_geometry import object_support_parts
        clouds = object_support_parts(env)
    local = np.concatenate(clouds)
    n = np.r_[-coef[:2],1.]
    n /= np.linalg.norm(n)
    fixture = {}
    if verify_support:
        import mujoco
        m = env.solver.mj_model
        data = mujoco.MjData(m)
        env.solver._update_mjc_data(data,env.model,env.state_0)
        mujoco.mj_kinematics(m,data)
        mapping = env.solver.mjc_geom_to_newton_shape.numpy()[0]
        g, = np.flatnonzero(mapping==table)
        geoms = np.flatnonzero(np.isin(mapping,shapes))
        assert len(geoms)==len(shapes)
        o = geoms[0]
        for field in (m.geom_friction,m.geom_solref,m.geom_solimp):
            assert np.all(field[geoms]==field[o])
        expected_type = mujoco.mjtGeom.mjGEOM_BOX if verify_support=="box" else mujoco.mjtGeom.mjGEOM_PLANE
        assert m.geom_type[g] == expected_type
        np.testing.assert_allclose(data.geom_xmat[g].reshape(3,3)[:,2],n,atol=1e-6)
        top = data.geom_xpos[g] + n * (m.geom_size[g,2] if verify_support=="box" else 0.)
        assert abs((top-[0,0,coef[2]])@n) < 1e-6
        fixture=dict(object_collision_count=len(shapes), mesh_vertices=[int(m.mesh_vertnum[m.geom_dataid[k]]) for k in geoms],
                     friction=m.geom_friction[[g,o]].tolist(),solref=m.geom_solref[[g,o]].tolist(),
                     solimp=m.geom_solimp[[g,o]].tolist(),mass=float(m.body_mass[m.geom_bodyid[o]]),
                     inertia=m.body_inertia[m.geom_bodyid[o]].tolist(),dt=env.sim_dt)
    s0,s1 = env.state_0,env.state_1
    hand = env.scene.layout.hand("right")
    q = s0.joint_q.numpy()
    root = list(obj.root.free_q_ids)
    if pose is not None:
        q[root] = pose
    if align:
        p = q[root]
        cloud = Rotation.from_quat(p[3:]).apply(local) + p[:3]
        dz = -np.min((cloud - np.array([0.,0.,coef[2]])) @ n) / n[2]
    q[list(obj.root.free_q_ids)[2]] += dz
    q[hand.wrist_pos_q_ids[0]] += .8
    s0.joint_q.assign(q)
    s0.joint_qd.zero_()
    newton.eval_fk(env.model,s0.joint_q,s0.joint_qd,s0)
    targets = np.asarray(env.scene.robot_reference.joint_target[0])
    ctrl = env.control.joint_target_pos.numpy()
    ctrl[:] = 0
    ctrl[:len(targets)] = targets
    ctrl[hand.wrist_pos_dof_ids[0]] += .8
    env.control.joint_target_pos.assign(ctrl)
    def gap(p):
        points = Rotation.from_quat(p[3:]).apply(local) + p[:3]
        return ((points-np.array([0.,0.,coef[2]]))@n).min()
    first = s0.body_q.numpy()[body].copy()
    if pose is not None:
        expected = np.array(pose, copy=True)
        expected[2] += dz
        np.testing.assert_allclose(first, expected, atol=1e-6)
    init_gap = gap(first)
    min_gap = init_gap
    contacts = 0
    peak_angle = peak_distance = 0.
    com_local = env.model.body_com.numpy()[body]
    for step in range(round(count / (30*env.sim_dt))):
        s0.clear_forces()
        env.control.joint_f.zero_()
        env.solver.step(s0,s1,env.control,env.contacts,env.sim_dt)
        env.solver.update_contacts(env.contacts,s1)
        ct = env.contacts
        nc = int(ct.rigid_contact_count.numpy()[0])
        a,b = ct.rigid_contact_shape0.numpy()[:nc],ct.rigid_contact_shape1.numpy()[:nc]
        object_a = np.isin(a,shapes)
        item = object_a|np.isin(b,shapes)
        if np.any(item & ~((a==table)|(b==table))):
            raise ValueError("Object touched another body")
        contacts += int(item.any())
        s0,s1 = s1,s0
        last = s0.body_q.numpy()[body]
        min_gap = min(min_gap,gap(last))
        orientation = Rotation.from_quat(last[3:])
        angle = np.rad2deg((Rotation.from_quat(first[3:]).inv()*orientation).magnitude())
        peak_angle = max(peak_angle, angle)
        peak_distance = max(peak_distance, np.linalg.norm(last[:3]-first[:3])*1000)
        if trace is not None:
            points = np.where(object_a[:,None], ct.rigid_contact_point0.numpy()[:nc],
                              ct.rigid_contact_point1.numpy()[:nc])[item]
            normals = ct.rigid_contact_normal.numpy()[:nc][item]
            forces = ct.force.numpy()[:nc,:3][item]
            loads = np.maximum(0., -np.einsum("ij,ij->i", normals, forces))
            trace.append(dict(time_s=(step+1)*env.sim_dt, pose=last.tolist(), angle_deg=angle,
                              com=(last[:3]+orientation.apply(com_local)).tolist(),
                              world_points=(orientation.apply(points)+last[:3]).tolist() if len(points) else [],
                              forces_on_object=(forces*np.where(object_a[item],1.,-1.)[:,None]).tolist(),
                              local_points=points.tolist(), loads_N=loads.tolist()))
    if not contacts:
        raise ValueError("No table contact")
    rot = Rotation.from_quat(first[3:]).inv()*Rotation.from_quat(last[3:])
    return dict(rotation_deg=np.rad2deg(rot.magnitude()),drift_mm=float(np.linalg.norm(last[:3]-first[:3])*1000),
                initial_signed_gap_mm=float(init_gap*1000),max_penetration_mm=float(max(0,-min_gap)*1000),table_contact_steps=contacts,
                peak_rotation_deg=float(peak_angle),peak_drift_mm=float(peak_distance),reset_dz_mm=float(dz*1000),fixture=fixture)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch and verify missing HO-Cap depth frames and labels")
    args = parser.parse_args()
    wp.set_device("cpu")
    for folder in sorted((RUNS / "sdk_shared_cohort_table_v2/training").iterdir()):
        source = json.loads((folder / "source.json").read_bytes())
        if source["object_id"] != "G19_3":
            continue
        output = OUTPUT / folder.name
        output.mkdir(exist_ok=True, parents=True)
        if args.fetch:
            from fetch_heldout_depth_frames import fetch_window
            fetch_window(source, {"depth_camera_serials": CAMERAS}, DATA,
                         RUNS / "ego_retarget_goal_review_v1/hocap",
                         RUNS / "phase2_source_selection_v1/archive_urls.yaml",
                         output / "intake.json", include_labels=True)
        first,last = source["frames"]
        frames = [first,(first+last)//2,last]
        coef, fits = estimate(source["sequence"],frames)
        parquet, = folder.rglob("data.parquet")
        with np.load(parquet.with_name("reference_inputs.npz")) as ref:
            pos = ref["object_body_position"][:,0]
            quat = ref["object_body_wxyz"][:,0]
        old = json.loads(parquet.with_name("export.json").read_bytes())["physics"]["table"]["z_intercept_m"]
        before=json.loads((RUNS/"sdk_shared_training_coverage_1255680_v1/before_hand_contact.json").read_bytes())
        row, = [r for r in before if source["sequence"] == r["sequence"]]
        count = row["free_intervals"]
        rotations = Rotation.from_quat(quat[[0,count]][:,[1,2,3,0]])
        result=dict(sequence=source["sequence"], frames=frames, coefficients_z_xy1=coef.tolist(), fits=fits,
                    delta_height_at_start_mm=float((pos[0,:2]@coef[:2]+coef[2]-old)*1000),
                    camera_frame_height_span_mm=float(1000*np.ptp([np.r_[pos[0,:2],1]@s["coef_z_xy1"] for s in fits])),
                    intervals=count, source_rotation_deg=float(np.rad2deg((rotations[0].inv()*rotations[1]).magnitude())),
                    source_drift_mm=float(1000*np.linalg.norm(pos[count]-pos[0])),
                    baseline=passive(parquet,np.array([0.,0.,old]),count), depth=passive(depth_scene(parquet,coef,OUTPUT/folder.name/"flash"),coef,count))
        # Keep the fitted plane and initial orientation, translate only along world Z
        # until the lowest collision vertex just touches the measured table.
        lift = -result["depth"]["initial_signed_gap_mm"] / 1000 * np.linalg.norm(np.r_[-coef[:2], 1.])
        variant = OUTPUT/folder.name/"flash"/parquet.relative_to(next(p for p in parquet.parents if p.name == "flash"))
        result["depth_touching_at_reset"] = passive(variant,coef,count,dz=lift)
        result["reset_lift_mm"] = lift * 1000
        assert abs(result["depth_touching_at_reset"]["initial_signed_gap_mm"]) < .01
        path=OUTPUT/folder.name/"comparison.json"
        path.write_text(json.dumps(result,indent=2))
        print(path, result["baseline"],result["depth"],flush=True)


if __name__ == "__main__":
    main()



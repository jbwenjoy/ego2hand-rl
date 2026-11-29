"""Measure passive downslope braking of the actual S1 carton on its native table."""
import argparse
from pathlib import Path
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.artifacts import file_pin, verify_file_pin
from supermimic_research.strict_json import write_json


def slide(path):
    model = mujoco.MjModel.from_binary_path(str(path))
    d = mujoco.MjData(model)
    carton = model.geom("carton_collision").id
    table = model.geom("table").id
    dof = model.jnt_dofadr[model.joint("carton_free").id]
    body = model.body("carton").id
    pairs = ((model.pair_geom1 == carton) & (model.pair_geom2 == table)
             | (model.pair_geom2 == carton) & (model.pair_geom1 == table))
    mu, = model.pair_friction[pairs, 0]
    assert dof >= 6
    d.qpos[model.jnt_qposadr[model.joint("wrist_free").id]] += 1.
    mujoco.mj_forward(model, d)
    normal = d.geom_xmat[table].reshape(3, 3)[:, 2].copy()
    gravity_normal = -model.opt.gravity @ normal
    tangent = model.opt.gravity + gravity_normal * normal
    gravity_down = np.linalg.norm(tangent)
    down = tangent / gravity_down
    dt = model.opt.timestep
    # Rest the carton on its broad face to reduce rocking. Align the shortest
    # principal mesh axis to the table normal, then seat the lowest vertex.
    mesh = model.geom_dataid[carton]
    start_vertex = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start_vertex:start_vertex + model.mesh_vertnum[mesh]].astype(float)
    vertices = vertices @ d.geom_xmat[carton].reshape(3, 3).T + d.geom_xpos[carton]
    _, _, axes = np.linalg.svd(vertices - vertices.mean(axis=0), full_matrices=False)
    short_axis = axes[-1]
    turn, _ = Rotation.align_vectors(normal[None], short_axis[None])
    pose = model.jnt_qposadr[model.joint("carton_free").id]
    rot = Rotation.from_quat(d.qpos[pose + 3:pose + 7], scalar_first=True)
    d.qpos[pose + 3:pose + 7] = (turn * rot).as_quat(scalar_first=True)
    mujoco.mj_forward(model, d)
    vertices = model.mesh_vert[start_vertex:start_vertex + model.mesh_vertnum[mesh]]
    lowest = ((vertices @ d.geom_xmat[carton].reshape(3, 3).T + d.geom_xpos[carton] - d.geom_xpos[table]) @ normal).min()
    d.qpos[pose:pose + 3] -= lowest * normal
    mujoco.mj_forward(model, d)

    def step():
        mujoco.mj_step(model, d)
        for contact in d.contact:
            if carton in contact.geom and table not in contact.geom:
                raise ValueError("Unexpected hand-carton contact in passive slide")

    quiet_steps = 0
    for _ in range(round(4.0 / dt)):
        step()
        rest_speed = np.linalg.norm(d.qvel[dof:dof + 3])
        quiet = rest_speed < 0.001 and np.linalg.norm(d.qvel[dof + 3:dof + 6]) < 0.02
        quiet_steps = quiet_steps + 1 if quiet else 0
        if quiet_steps * dt >= 0.1:
            break
    else:
        raise ValueError("Carton did not settle before the slide")
    settle_time = d.time
    d.qvel[dof:dof + 3] = 0.25 * down
    mujoco.mj_forward(model, d)
    start = d.xipos[body].copy()
    initial_rotation = d.xmat[body].reshape(3, 3).copy()
    distances, angles = [], []
    for _ in range(round(0.12 / dt)):
        step()
        mujoco.mj_kinematics(model, d)
        distances.append(float((d.xipos[body] - start) @ down))
        cosine = (np.trace(initial_rotation.T @ d.xmat[body].reshape(3, 3)) - 1.) / 2.
        angles.append(float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))))
    speeds = np.diff([0., *distances]) / dt
    times = (0.5 + np.arange(len(speeds))) * dt
    end = np.flatnonzero(speeds < 0.05)
    if not end.size:
        raise ValueError("Slide did not slow below 0.05 m/s")
    window = (times < times[end[0]]) & (speeds < 0.20)
    if window.sum() < 5:
        raise ValueError("Insufficient samples in the braking interval")
    slope = np.polyfit(times[window], speeds[window], 1)[0]
    return dict(scene=file_pin(path), table_mu=mu, settle_time_s=settle_time, rest_speed_mm_s=rest_speed * 1000,
        effective_mu=(gravity_down - slope) / gravity_normal, slope_deg=np.rad2deg(np.arccos(normal[2])),
        fitted_deceleration_m_s2=-slope, theoretical_stop_mm=1000 * 0.25 ** 2 / (2 * (mu * gravity_normal - gravity_down)),
        peak_downslope_travel_mm=1000 * max(distances), peak_orientation_change_deg=max(angles),
        terminal_downslope_speed_mm_s=1000 * speeds[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.results.read_bytes())["rows"]
    selected = []
    for i, row in enumerate(rows):
        c = row["condition"]
        if (c["hand_mu"], c["time_constant_ms"], c["damping_ratio"], c["mass_kg"], c["grasp_shift_frames"]) == (0.7, 6, 1, 0.15, 0):
            path = args.results.parent / f"case_{i:02d}" / "report.json"
            selected.append(slide(verify_file_pin(json.loads(path.read_bytes())["mjb"])))
    if sorted(x["table_mu"] for x in selected) != [0.5, 0.6, 0.7]:
        raise ValueError("Expected all three study table coefficients")
    write_json(args.output, dict(study=file_pin(args.results), tool=file_pin(__file__), rows=selected))

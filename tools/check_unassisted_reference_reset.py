"""Replay the exact source reset with the hand parked, preserving object and table."""
import argparse
from pathlib import Path

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from evaluate_flash_wuji_quality import source_truth
from probe_flash_wuji_replay import rebuilt
from supermimic_research.artifacts import file_pin
from supermimic_research.strict_json import write_json


def check(reference, actor, direct_trace, frames, output):
    wp.set_device("cpu")
    env = rebuilt(reference, actor, True)
    s0, s1 = env.state_0, env.state_1
    hand = env.scene.layout.hand("right")
    obj = env.scene.objects[0]
    bid = obj.bodies[0].body_id
    initial = s0.body_q.numpy()[bid].copy()
    with np.load(direct_trace, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["body_q"][0, bid], initial)
        offsets = archive["contact_offsets"]
        initial_rows = archive["contact_rows"][:offsets[1]]
    names = env.model.shape_label
    initial_pairs = [
        dict(a=names[int(a)], b=names[int(b)], signed_distance_mm=1000*float(dist))
        for a, b, dist in initial_rows[:, :3]
    ]
    q = s0.joint_q.numpy()
    q[hand.wrist_pos_q_ids[0]] += .8
    s0.joint_q.assign(q)
    newton.eval_fk(env.model, s0.joint_q, s0.joint_qd, s0)
    np.testing.assert_allclose(s0.body_q.numpy()[bid], initial, atol=1e-7, rtol=0)
    targets = env.control.joint_target_pos.numpy()
    robot_target = env.scene.robot_reference.joint_target[0]
    targets[:len(robot_target)] = robot_target
    targets[hand.wrist_pos_dof_ids[0]] += .8
    env.control.joint_target_pos.assign(targets)
    hand_ids = [i for link in hand.link_geometry for i in link.shape_ids]
    obj_ids = list(obj.shapes.ids())
    trajectory = [initial]
    for _ in range(frames):
        for _ in range(env.config.sim.substeps):
            s0.clear_forces()
            env.control.joint_f.zero_()
            env.solver.step(s0, s1, env.control, env.contacts, env.sim_dt)
            env.solver.update_contacts(env.contacts, s1)
            ct = env.contacts
            count = int(ct.rigid_contact_count.numpy()[0])
            a = ct.rigid_contact_shape0.numpy()[:count]
            b = ct.rigid_contact_shape1.numpy()[:count]
            if ((np.isin(a, hand_ids) & np.isin(b, obj_ids)) | (np.isin(b, hand_ids) & np.isin(a, obj_ids))).any():
                raise ValueError("Parked hand contacted the object")
            s0, s1 = s1, s0
        trajectory.append(s0.body_q.numpy()[bid].copy())
    poses = np.stack(trajectory)
    src, _, ids = source_truth(reference)
    rot = Rotation.from_quat(poses[:, 3:])
    src_rot = Rotation.from_matrix(src[:len(poses), :3, :3])
    report = dict(reference=file_pin(reference), actor=file_pin(actor), direct_trace=file_pin(direct_trace),
                  parked_hand_offset_x_m=.8, source_frames=ids[:len(poses)].tolist(),
                  first_direct_substep_pairs=initial_pairs,
                  simulated_rotation_deg=np.rad2deg((rot[0].inv()*rot).magnitude()).tolist(),
                  source_rotation_deg=np.rad2deg((src_rot[0].inv()*src_rot).magnitude()).tolist(),
                  simulated_translation_mm=(1000*np.linalg.norm(poses[:, :3]-poses[0, :3], axis=1)).tolist(),
                  source_translation_mm=(1000*np.linalg.norm(src[:len(poses), :3, 3]-src[0, :3, 3], axis=1)).tolist())
    write_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "actor", "direct-trace", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    a = parser.parse_args()
    check(a.reference, a.actor, a.direct_trace, a.frames, a.output)

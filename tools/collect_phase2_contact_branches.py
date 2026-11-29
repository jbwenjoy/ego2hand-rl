"""Record equal-start, unassisted FlashCHORD action branches and causal contact features."""
import argparse
from dataclasses import replace
import json
from functools import partial
from pathlib import Path
import time

import jax.numpy as jnp
import mujoco
import numpy as np
from omegaconf import OmegaConf
import warp as wp

from collect_wuji_local_action_pairs import initialize
from flash_chord.configuration import instantiate_typed
from flash_chord.embodiments.base import Embodiment
from flash_chord.evaluation.harness import apply_evaluation_composition
from flash_chord.lifecycle.curriculum import FixedCurriculum
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.scene.setup import setup_scene
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from supermimic_research.artifacts import file_pin
from supermimic_research.runtime.flash_multiref import scan_extents_m
from supermimic_research.runtime.flash_quality import SolverRecorder
from supermimic_research.strict_json import write_json


def features(env, object_id, impulses, history_available, friction):
    solver = env.solver
    model = solver.mj_model
    data = mujoco.MjData(model)
    solver._update_mjc_data(data, env.model, env.state_0)
    mujoco.mj_forward(model, data)
    obj = model.body(f"{object_id}_{object_id}").id
    obj_geom, = [i for i in range(model.ngeom) if model.geom_bodyid[i] == obj
                 and (model.geom_contype[i] or model.geom_conaffinity[i])]
    np.testing.assert_allclose(data.xpos[obj], env.state_0.body_q.numpy()[env.scene.objects[0].bodies[0].body_id, :3], atol=2e-6, rtol=0)
    mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
    labels = env.model.shape_label
    box_rotation = data.xmat[obj].reshape(3, 3)
    result = []
    for finger in range(1, 6):
        geom, = [i for i, shape in enumerate(mapping) if shape >= 0
                 and labels[shape].split("/")[-1] == f"right_finger{finger}_tip_sensor_col"]
        points = np.zeros(6)
        distance = mujoco.mj_geomDistance(model, data, geom, obj_geom, 2., points)
        if distance >= 2.:
            raise ValueError("Fingertip distance out of measurement range")
        normal = (points[3:] - points[:3]) / distance if abs(distance) > 1e-7 else np.zeros(3)
        jac_pad, jac_box = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jac_pad, None, points[:3], model.geom_bodyid[geom])
        mujoco.mj_jac(model, data, jac_box, None, points[3:], obj)
        velocity = (jac_pad - jac_box) @ data.qvel
        result.extend([distance, *(box_rotation.T @ normal), *(box_rotation.T @ velocity)])
    return np.array([*result, *impulses, float(history_available), model.body_mass[obj],
                     *model.body_inertia[obj], *model.body_ipos[obj], friction], dtype=np.float32)


def contact_variant(env, ms):
    solver=env.solver
    m=solver.mj_model
    mapping=solver.mjc_geom_to_newton_shape.numpy()[0]
    shapes=[*env.scene.objects[0].shapes.ids(), *env.scene.support.shapes.ids()]
    geoms=[i for i,s in enumerate(mapping) if s in shapes and (m.geom_contype[i] or m.geom_conaffinity[i])]
    if len(geoms)!=2:
        raise ValueError("Expected one moving box and one table collision geometry")
    native=solver.mjw_model.geom_solref.numpy().copy()
    np.testing.assert_allclose(native[0,geoms,0], .020, atol=1e-8, rtol=0)
    np.testing.assert_allclose(native[0,geoms,1], 1.)
    native[0,geoms]=[ms/1000,1.]
    solver.mjw_model.geom_solref.assign(native)
    m.geom_solref[geoms]=[ms/1000,1.]
    np.testing.assert_array_equal(native,solver.mjw_model.geom_solref.numpy())


def run_branch(setup, cfg, stage, extent, obj, frame, snapshot, action, ms, *, actor=None, warm_steps=0):
    from supermimic_research.runtime.phase2_contact import apply_contact_profile
    configure = apply_contact_profile if actor is not None else None
    if ms is not None:
        configure = partial(contact_variant, ms=ms)
    env, bridge, start = initialize(setup, frame, snapshot, cfg, stage, extent,
        configure_before_reset=configure,
        actor=actor,warm_steps=warm_steps)
    initial = np.r_[start["obs0"], start["ctx0"]]
    neutral = np.zeros_like(action) if actor is None else actor(start["obs0"])
    path = np.tile(neutral, (3,1))
    path[0] += action
    history = np.zeros(3)
    privileged = features(env, obj, history, False, cfg.scene.contact_friction)
    recorder = SolverRecorder(env)
    rows = []
    try:
        for t in range(3):
            current = path[t]
            if np.any(env.object_control_scale.numpy()):
                raise ValueError("Object assistance was active")
            tr = bridge.step(jnp.asarray(current[None]))
            samples = np.asarray(recorder.samples[-env.config.sim.substeps:])
            rows_contact = np.concatenate(recorder.contact_rows[-env.config.sim.substeps:])
            a, b = rows_contact[:, 0], rows_contact[:, 1]
            hand_box = ((np.isin(a, recorder.hand_ids) & np.isin(b, recorder.object_ids)) |
                        (np.isin(b, recorder.hand_ids) & np.isin(a, recorder.object_ids)))
            contact = rows_contact[hand_box]
            normal = contact[:, 3:6]
            forces = contact[:, 6:9]
            tangential = forces - np.sum(forces * normal, axis=1, keepdims=True) * normal
            history = np.array([samples[:, 0].sum(), samples[:, 1].sum(),
                                np.linalg.norm(tangential, axis=1).sum()]) * env.sim_dt
            nxt = np.r_[np.asarray(tr.terminal_observation).ravel(), extent,
                        np.asarray(tr.terminal_critic_context).ravel()]
            term, trunc = bool(np.asarray(tr.terminated)[0]), bool(np.asarray(tr.truncated)[0])
            rows.append((nxt.copy(), features(env, obj, history, True, cfg.scene.contact_friction), np.asarray(tr.objective_terms).ravel().copy(),
                         np.array([term, trunc]), samples))
            if term or trunc:
                break
    finally:
        recorder.close()
    valid = np.arange(3) < len(rows)
    while len(rows) < 3:
        rows.append(tuple(np.zeros_like(v) for v in rows[0]))
    return start, dict(state=initial, privileged=privileged, valid=valid, action=path[0], action_path=path,
        **{k:np.stack(values) for k, values in zip(("next_state","next_privileged","objectives","stop","contacts"), zip(*rows))})


def main(args):
    split = json.loads(args.config.read_bytes())
    if args.subject not in split["training_subjects"] + split["legacy_development_diagnostic"] + split["new_development"]:
        raise ValueError("Only training and development inputs belong in this acquisition")
    if wp.get_cuda_device_count():
        raise ValueError("CPU collection requires hidden CUDA devices")
    wp.set_device("cpu")
    meta = read_checkpoint_metadata(args.checkpoint)
    config = checkpoint_config(meta)
    term = config["env"]["termination"]
    apply_evaluation_composition(config, world_count=1, reset_mode="explicit")
    config["env"]["termination"] = term
    cfg = OmegaConf.create(config)
    cfg.env.capture_terminal_state = True
    curriculum = instantiate_typed(cfg.curriculum, FixedCurriculum)
    stage = replace(curriculum.stages[int(meta["curriculum_stage"])], voc_scale=0.)
    setup = setup_scene(parquet=args.parquet, control_fps=30., motion_speed=1., source_frame_playback=True,
        embodiment=instantiate_typed(cfg.embodiment, Embodiment), collision=instantiate_typed(cfg.collision, CollisionPolicy),
        world_count=1, include_support=True, decompose_objects=cfg.scene.decompose_objects,
        object_scale_min=1., object_scale_max=1., contact_friction=cfg.scene.contact_friction,
        object_free_joint_damping=cfg.scene.object_free_joint_damping)
    export = json.loads(args.parquet.with_name("export.json").read_bytes())
    if export["original_sequence"].split("/")[0] != f"subject_{args.subject}":
        raise ValueError("Participant differs from reference")
    extent = scan_extents_m(setup.parquet_path)
    with np.load(args.trace) as z:
        snapshot = {k:z[k] for k in ("sim_wrist","sim_qpos","world_from_carton_sim")}
        truth = z["world_from_carton_source"]
        if args.seed_kind == "preloaded_source":
            # Controlled local grasp probes. These source poses need not be
            # reachable by a policy from the first frame.
            snapshot["sim_wrist"] = z["target_wrist"]
            snapshot["sim_qpos"][:,7:27] = z["target_finger_q"]
            snapshot["world_from_carton_sim"] = truth
    ref_path = args.parquet.with_name("reference_inputs.npz")
    with np.load(ref_path) as ref:
        np.testing.assert_allclose(ref["object_body_position"][:, 0], truth[:, :3, 3], atol=1e-6, rtol=0)
    spec = split["diagnostic_protocol"]
    actions = [np.zeros(26, np.float32) for _ in range(spec["zero_repeats"])]
    for axis in spec["axes"]:
        for sign in [-1, 1]:
            pulse = np.zeros(26, np.float32)
            pulse[axis] = sign * spec["normalized_pulse"]
            actions.append(pulse)
    if min(args.frames) < 0 or max(args.frames) + 3 >= len(truth):
        raise ValueError("Incomplete source future")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"inputs.json", dict(config=file_pin(args.config), collector=file_pin(__file__),
        reference=file_pin(ref_path), checkpoint=file_pin(args.checkpoint), parquet=file_pin(args.parquet),
        trace=file_pin(args.trace), frames=args.frames, subject=args.subject, seed_kind=args.seed_kind,
        friction=cfg.scene.contact_friction, reference_sequence=export["original_sequence"],
        box_and_table_geom_solref_ms_override=args.contact_time_ms, initializer=file_pin(Path(__file__).with_name("collect_wuji_local_action_pairs.py")),
        privilege="Five pad-object signed distances, directions and relative point velocities in object axes; previous hand and table normal impulses and hand tangential magnitude impulse; observed-history flag; mass, principal inertias, local COM and material friction."))
    for frame in args.frames:
        t0 = time.monotonic()
        common, rows = None, []
        for action in actions:
            start, data = run_branch(setup,cfg,stage,extent,export["object_id"],frame,
                                     None if args.seed_kind=="reference" else snapshot,action,args.contact_time_ms)
            if common is None:
                common = start
            else:
                for k in start:
                    np.testing.assert_array_equal(common[k], start[k], err_msg=k)
            rows.append(data)
        for k in rows[0]:
            np.testing.assert_array_equal(rows[0][k], rows[1][k], err_msg=k)
        arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("Nonfinite branch")
        np.savez_compressed(args.out/f"frame_{frame:04d}.npz", **arrays, **common, source_future=truth[frame+1:frame+4])
        print(frame, int(arrays["valid"].sum()), round(time.monotonic()-t0,2), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint","parquet","trace","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--contact-time-ms", type=int, choices=[6,12])
    parser.add_argument("--seed-kind", choices=["reference","offline","preloaded_source"], required=True)
    main(parser.parse_args())

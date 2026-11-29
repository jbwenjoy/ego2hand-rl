"""Run and independently replay the first whiteboard stroke and return on Warp 3.11."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from replay_wipe_timestep import _work_reference, corrected_inputs, read, rebuilt, source_truth
from supermimic_research.artifacts import file_pin
from supermimic_research.ego.contact_relations import tangent_path_metrics
from supermimic_research.runtime.flash_newton15 import legacy_dof_targets
from supermimic_research.runtime.flash_quality import FaceRecorder, STATES, play_recorded_controls, world_tips
from supermimic_research.runtime.whiteboard_feedback import WhiteboardFeedback, WhiteboardFeedbackCfg
from supermimic_research.strict_json import write_json


def score(trace, recorder, origin, basis, point, target_xy, intended, truth, human, strokes):
    substeps = recorder.env.config.sim.substeps
    obj = trace["body_q"][:, recorder.obj_id]
    count = len(obj) - 1
    rotation = Rotation.from_quat(obj[:, 3:])
    xy = ((obj[:, :3] + rotation.apply(point) - origin) @ basis)[:, :2]
    weight = float(recorder.env.model.body_mass.numpy()[recorder.obj_id]) * 9.81
    metrics = trace["substep_contacts"].reshape(count, substeps, -1)
    hand = metrics[:, :, 0].mean(1) / weight
    work = np.asarray(recorder.work_load).reshape(count, substeps).mean(1) / weight
    loaded = (hand >= .1) & (work >= .1) & intended[:count]
    sections = []
    for start, end in strokes:
        stop = min(count, end + 1)
        row = dict(intervals=[start, end], loaded=int(loaded[start:stop].sum()))
        if stop > start:
            points = slice(start, stop + 1)
            ref_move, actual_move = target_xy[stop] - target_xy[start], xy[stop] - xy[start]
            row.update(tangent_path_metrics(target_xy[points], xy[points], np.ones(stop - start, bool)))
            distance = float(np.linalg.norm(ref_move))
            row["signed_net_mm"] = float(1000 * (ref_move @ actual_move) / distance) if distance else None
        sections.append(row)
    errors = obj[:, :3] - truth[:count + 1, :3, 3]
    angles = (rotation.inv() * Rotation.from_matrix(truth[:count + 1, :3, :3])).magnitude()
    tips = world_tips(trace["body_q"], recorder.hand) - human[:count + 1]
    report = dict(executed=count, source_intervals=len(intended),
                  peak_lift_mm=float((obj[:, 2].max() - obj[0, 2]) * 1000),
                  loaded_work_intervals=int(loaded.sum()), strokes=sections,
                  max_object_overlap_mm=float(metrics[:, :, 3].max() * 1000),
                  max_self_overlap_mm=float(metrics[:, :, 4].max() * 1000),
                  max_joint_excursion_deg=float(np.rad2deg(metrics[:, :, 5].max())),
                  rms_position_mm=float(np.sqrt(np.mean(np.sum(errors**2, axis=-1))) * 1000),
                  rms_orientation_deg=float(np.rad2deg(np.sqrt(np.mean(angles**2)))),
                  rms_tip_mm=float(np.sqrt(np.mean(np.sum(tips**2, axis=-1))) * 1000))
    return report, dict(obj=obj, xy=xy, hand_bw=hand, face_bw=work, loaded=loaded)


def run(legacy: Path, config: Path, output: Path):
    legacy = legacy.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(legacy):
        raise ValueError("Use a separate results directory outside the legacy checkout")
    paths, actor, parquet = corrected_inputs(legacy)
    truth, human, _ = source_truth(parquet)
    origin, basis, intended, xy, point = _work_reference(parquet, truth)
    source_strokes = read(paths["segments"])["segments"][:2]
    windows = [row["intervals"] for row in source_strokes]
    with np.load(paths["commands"], allow_pickle=False) as saved:
        tape = {name: saved[name] for name in saved.files}
    settings = read(config)
    cfg = WhiteboardFeedbackCfg(**settings)

    def scene():
        env = rebuilt(parquet, actor, True, contact_cone="elliptic", contact_capacity=4096)
        env.reset(frame_id=0)
        return env, FaceRecorder(env, point, env.config.observation.work_face_radius_m)

    output.mkdir(parents=True, exist_ok=False)
    wp.set_device("cpu")
    with legacy_dof_targets():
        env, rec = scene()
        feedback = WhiteboardFeedback(env, cfg, tape, origin=origin, basis=basis, site=point, xy=xy)
        trace, terminal = play_recorded_controls(env, rec, tape, controller=feedback)
        report, signals = score(trace, rec, origin, basis, point, xy, intended, truth, human, windows)
        limits = read(legacy / "runs/multiskill_oakink_compact_v1/frozen_recipe.json")["gates"]
        report.update(terminal=terminal, profile="warp311", contact_cone="elliptic", config=file_pin(config),
                      command_prior=file_pin(paths["commands"]), reference=file_pin(parquet),
                      packages={name: version(name) for name in ("newton", "mujoco", "mujoco-warp", "warp-lang")},
                      original_strokes=source_strokes, match_original_overlap_limits=(
                          report["max_object_overlap_mm"] <= limits["max_object_overlap_mm"]
                          and report["max_self_overlap_mm"] <= limits["max_self_overlap_mm"]),
                      independent_replay_exact=None)
        np.savez_compressed(output / "commands.npz", **trace)
        np.savez_compressed(output / "signals.npz", **signals)
        write_json(output / "result.json", report)
        fresh, replay_rec = scene()
        replay, replay_terminal = play_recorded_controls(fresh, replay_rec, trace)
        for field in (*STATES, "substep_contacts", "contact_offsets", "contact_rows"):
            np.testing.assert_array_equal(replay[field], trace[field], err_msg=field)
        np.testing.assert_array_equal(replay_rec.work_load, rec.work_load)
        if replay_terminal != terminal:
            raise ValueError("Independent replay changed the termination interval")
        report["independent_replay_exact"] = True
        write_json(output / "result.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.legacy_root, args.config, args.out)
    print(result["executed"], result["loaded_work_intervals"], result["independent_replay_exact"])

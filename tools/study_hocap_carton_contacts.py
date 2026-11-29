"""Paired native MuJoCo replays on the published S1 carton controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from pathlib import Path

import mujoco
import numpy as np

from evaluate_hocap_carton import evaluate
from limit_hocap_carton_finger_rate import rate_limit
from sweep_hocap_wrist_table_margin import measure
from supermimic_research.artifacts import file_pin, verify_file_pin
from supermimic_research.ego.hocap_carton_control import replay
from supermimic_research.ego.source_stage_contract import load_frozen_stages, score_frozen_source_stages
from supermimic_research.strict_json import write_json

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Condition:
    hand_mu: float = 0.7
    table_mu: float = 0.6
    time_constant_ms: float = 6
    damping_ratio: float = 1
    mass_kg: float = 0.15
    grasp_shift_frames: float = 0


def conditions(cfg):
    nominal = Condition()
    yield nominal
    for hand, table in product(*cfg["hand_by_table_grid"]):
        case = replace(nominal, hand_mu=hand, table_mu=table)
        if case != nominal:
            yield case
    for key, field in [("additional_hand_mu", "hand_mu"), ("time_constant_ms", "time_constant_ms"),
                       ("damping_ratio", "damping_ratio"), ("mass_kg", "mass_kg")]:
        for value in cfg[key]:
            yield replace(nominal, **{field: value})
    for hand, shift in product(cfg["grasp_timing_hand_mu"], cfg["grasp_timing_shift_frames"]):
        yield replace(nominal, hand_mu=hand, grasp_shift_frames=shift)


def set_contacts(model, case):
    carton, table = model.geom("carton_collision").id, model.geom("table").id
    first, second = model.pair_geom1, model.pair_geom2
    box_pairs = (first == carton) | (second == carton)
    table_pair = box_pairs & ((first == table) | (second == table))
    hand_pairs = box_pairs & ~table_pair
    if table_pair.sum() != 1 or hand_pairs.sum() != 21:
        raise ValueError("Unexpected carton collision pairs")
    np.testing.assert_allclose(model.pair_friction[hand_pairs, :2], 0.7)
    np.testing.assert_allclose(model.pair_friction[table_pair, :2], 0.6)
    np.testing.assert_array_equal(model.pair_dim[box_pairs], 3)
    np.testing.assert_allclose(model.pair_solref[box_pairs, 0], 0.006)
    np.testing.assert_allclose(model.pair_solref[box_pairs, 1], 1.)
    model.pair_friction[hand_pairs, :2] = case.hand_mu
    model.pair_friction[table_pair, :2] = case.table_mu
    model.pair_solref[box_pairs] = [case.time_constant_ms / 1000, case.damping_ratio]
    body = model.body("carton").id
    np.testing.assert_allclose(model.body_mass[body], 0.15)
    if case.mass_kg != Condition().mass_kg:
        model.body_inertia[body] *= case.mass_kg / model.body_mass[body]
        model.body_mass[body] = case.mass_kg
        mujoco.mj_setConst(model, mujoco.MjData(model))


def run_case(job):
    case, folder, cfg, study = job
    folder.mkdir()
    parent = verify_file_pin(study["chosen"]["run"])
    report = json.loads(parent.read_bytes())
    model = mujoco.MjModel.from_binary_path(str(verify_file_pin(report["mjb"])))
    set_contacts(model, case)
    scene = folder / "scene.mjb"
    mujoco.mj_saveModel(model, str(scene))
    model = mujoco.MjModel.from_binary_path(str(scene))
    with np.load(verify_file_pin(report["trace"]), allow_pickle=False) as archive:
        base = dict(archive)
    clock, frames = base["source_nominal_time_s"], base["frame_index"]
    fingers = base["target_finger_q"]
    if case.grasp_shift_frames:
        envelope = np.interp(frames, cfg["grasp_timing_envelope_frames"], cfg["grasp_timing_envelope_values"])
        sample = frames + envelope * case.grasp_shift_frames
        shifted = np.column_stack([np.interp(sample, frames, q) for q in fingers.T])
        fingers, _ = rate_limit(shifted, clock, 30.)
        np.testing.assert_allclose(fingers[envelope == 0], base["target_finger_q"][envelope == 0], atol=1e-10, rtol=0)
    trace = replay(model, base["target_wrist"], fingers, clock, report["wrist"])
    if case == Condition():
        np.testing.assert_array_equal(trace["sim_qpos"], base["sim_qpos"])
        np.testing.assert_array_equal(trace["sim_qvel"], base["sim_qvel"])
    for key in ("world_from_carton_source", "source_right_hand21", "source_nominal_time_s", "target_wrist"):
        trace[key] = base[key]
    trace["target_finger_q"] = fingers
    np.savez_compressed(folder / "trace.npz", **trace)
    write_json(folder / "report.json", dict(parent=file_pin(parent), trace=file_pin(folder / "trace.npz"),
               mjb=file_pin(scene), condition=asdict(case)))
    source = verify_file_pin(study["source"])
    evaluate(folder / "report.json", source, verify_file_pin(study["original_protocol"]), folder / "evaluation.json")
    evaluation = json.loads((folder / "evaluation.json").read_bytes())
    stage = study["source_stage"]
    masks, contract = load_frozen_stages(verify_file_pin(stage), contract_sha256=stage["sha256"],
        raw_source_report_sha256=file_pin(ROOT / cfg["stage_source"])["sha256"],
        frames=frames, truth=trace["world_from_carton_source"])
    denom = model.body_mass[model.body("carton").id] * np.linalg.norm(model.opt.gravity) * np.diff(clock)
    gates, metrics = score_frozen_source_stages(masks, contract, contract["config"], trace["world_from_carton_sim"],
        trace["interval_hand_carton_normal_impulse_Ns"][1:] / denom,
        trace["interval_table_carton_normal_impulse_Ns"][1:] / denom, trace["interval_max_hand_contacts"][1:])
    gap = float(measure(model, trace).min())
    passed = evaluation["passed_numeric_development_gates"] and all(gates.values()) and gap >= cfg["minimum_hand_table_clearance_mm"]
    result = dict(condition=asdict(case), passed=passed, minimum_hand_table_gap_mm=gap, gates=evaluation["gates"],
                  stage_gates=gates, stage_metrics=metrics, metrics=evaluation["metrics"], phases=evaluation["phases"])
    write_json(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hocap_carton_contact_study.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    baseline = ROOT / cfg["baseline"]
    if file_pin(baseline)["sha256"] != cfg["baseline_sha256"]:
        raise ValueError("Unexpected development result")
    study = json.loads(baseline.read_bytes())
    cases = list(conditions(cfg))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "plan.json", dict(config=file_pin(args.config), tool=file_pin(__file__),
        baseline=file_pin(baseline), mujoco=mujoco.__version__, cases=[asdict(c) for c in cases]))
    jobs = [(case, args.out / f"case_{index:02d}", cfg, study) for index, case in enumerate(cases)]
    first = run_case(jobs[0])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [first, *pool.map(run_case, jobs[1:])]
    write_json(args.out / "results.json", dict(plan=file_pin(args.out / "plan.json"), rows=rows))
    print(f"{sum(row['passed'] for row in rows)}/{len(rows)} qualified settings")


if __name__ == "__main__":
    main()

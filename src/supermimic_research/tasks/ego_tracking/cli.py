"""The stable command-line entry point for the ego tracking task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _replay(args) -> dict:
    import mujoco
    import numpy as np

    from supermimic_research.artifacts import file_pin, verify_file_pin
    from supermimic_research.strict_json import write_json

    from .reference import load_reference, member_pin
    from .replay import integrate, load_carton_replay, metrics, read_controls

    ref = load_reference(args.reference)
    receipt = None
    if args.carton_archive:
        from hashlib import sha256
        from zipfile import ZipFile

        with ZipFile(args.input) as archive:
            if sha256(archive.read("scene.mjb")).hexdigest() != ref.manifest["files"]["scene.mjb"]["sha256"]:
                raise ValueError("Archived controls and reference must use the same compiled scene")
        model, binding, command, source = load_carton_replay(args.input)
        np.testing.assert_allclose(source, ref.object, atol=1e-9, rtol=0)
        input_pin = file_pin(args.input)
        recorded_engine = "native"
    else:
        receipt = json.loads((args.input / "rollout.json").read_bytes())
        if receipt["schema"] != "ego2hand.controls.v1" or receipt["reference"] != ref.identity:
            raise ValueError("Control trace uses a different prepared reference")
        model = mujoco.MjModel.from_binary_path(str(ref.model_path))
        binding = ref.binding
        command = read_controls(verify_file_pin({**receipt["controls"], "path": args.input / "controls.npz"}))
        input_pin = file_pin(args.input / "rollout.json")
        recorded_engine = receipt["backend"]
    if len(command.frame_end) > len(ref.frames) or not np.all(np.diff(command.frame_end) == ref.substeps):
        raise ValueError("Recorded controls do not follow the reference clock")
    engine = args.engine or recorded_engine
    device = args.device or (receipt["device"] if receipt and engine == recorded_engine else "cuda:0")
    nconmax = receipt["nconmax"] if receipt else 128
    njmax = receipt["njmax"] if receipt else 384
    evidence = integrate(model, binding, command, engine=engine, device=device, nconmax=nconmax, njmax=njmax)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "evidence.npz", **evidence)
    result = dict(
        schema="ego2hand.replay.v1", reference=ref.identity, input=input_pin, engine=engine,
        recorded_engine=recorded_engine, device=device if engine == "warp" else "cpu",
        metrics=metrics(model, binding, evidence, ref.object, command),
        evidence=member_pin(args.out / "evidence.npz"),
    )
    write_json(args.out / "replay.json", result)
    return result


def _score(args) -> dict:
    import mujoco

    from supermimic_research.artifacts import file_pin, verify_file_pin
    from supermimic_research.strict_json import write_json

    from .reference import load_arrays, load_reference
    from .replay import metrics, read_controls, score

    ref = load_reference(args.reference)
    model = mujoco.MjModel.from_binary_path(str(ref.model_path))
    cfg = json.loads(args.protocol.read_bytes())
    receipt = args.input / ("rollout.json" if args.live else "replay.json")
    report = json.loads(receipt.read_bytes())
    schema = "ego2hand.controls.v1" if args.live else "ego2hand.replay.v1"
    if report["schema"] != schema or report["reference"] != ref.identity:
        raise ValueError("Evidence uses a different schema or reference")
    if args.live:
        if "observed" not in report:
            raise ValueError("This rollout has no recorded contact evidence for live scoring")
        command = read_controls(verify_file_pin({**report["controls"], "path": args.input / "controls.npz"}))
        command.validate(model)
        actual = load_arrays(verify_file_pin({**report["observed"], "path": args.input / "observed.npz"}))
        actual.update(qpos=command.qpos, qvel=command.qvel)
        measurement = metrics(model, ref.binding, actual, ref.object, command)
        del measurement["max_qpos_delta"], measurement["max_qvel_delta"]
        result = score(model, ref, actual, measurement, cfg, None)
        result["rollout"] = file_pin(receipt)
    else:
        actual = load_arrays(verify_file_pin({**report["evidence"], "path": args.input / "evidence.npz"}))
        tolerance = 1e-9 if report["engine"] == "native" else 1e-5
        result = score(model, ref, actual, report["metrics"], cfg, tolerance)
        result["replay"] = file_pin(receipt)
    result["protocol"] = file_pin(args.protocol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.out, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ego2hand", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Bundle an existing HO-Cap MuJoCo retarget receipt")
    prepare.add_argument("--retarget-report", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)

    g2_prepare = commands.add_parser("prepare-g2", help="Pack the frozen G2 joint-position replay")
    for name in ("scene", "reference", "initial", "airborne", "baseline", "out"):
        g2_prepare.add_argument(f"--{name}", type=Path, required=True)
    g2_prepare.add_argument("--subdivide", type=int, default=1)

    g2_replay = commands.add_parser("replay-g2", help="Replay a G2 position trace in fresh physics")
    g2_replay.add_argument("input", type=Path)
    g2_replay.add_argument("--engine", choices=("native", "warp"), default="native")
    g2_replay.add_argument("--device", default="cuda:0")
    g2_replay.add_argument("--nconmax", type=int, default=256)
    g2_replay.add_argument("--njmax", type=int, default=1024)
    g2_replay.add_argument("--disable-noslip", action="store_true", help="Run the explicit NoSlip ablation")
    g2_replay.add_argument("--out", type=Path, required=True)

    train = commands.add_parser("train", help="Train an RSL-RL PPO policy from a prepared reference bank")
    train.add_argument("--reference", action="append", type=Path, required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--resume", type=Path)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--out", type=Path, required=True)

    sac = commands.add_parser("train-sac", help="Train an RSL-RL 6 SAC comparison policy")
    sac.add_argument("--reference", action="append", type=Path, required=True)
    sac.add_argument("--config", type=Path, required=True)
    sac.add_argument("--resume", type=Path)
    sac.add_argument("--device", default="cuda:0")
    sac.add_argument("--out", type=Path, required=True)

    infer = commands.add_parser("infer", help="Execute one complete or terminal rollout and record applied commands")
    infer.add_argument("--reference", type=Path, required=True)
    agent = infer.add_mutually_exclusive_group(required=True)
    agent.add_argument("--run", type=Path, help="A trained PPO or SAC run directory")
    agent.add_argument("--zero", action="store_true", help="Drive the reference with zero policy residual")
    infer.add_argument("--config", type=Path, help="Task configuration for the zero residual baseline")
    infer.add_argument("--device", default="cuda:0")
    infer.add_argument("--out", type=Path, required=True)

    replay = commands.add_parser("replay", help="Re-integrate substep controls in fresh physics")
    replay.add_argument("input", type=Path)
    replay.add_argument("--carton-archive", action="store_true", help="Input is the original data-only carton ZIP")
    replay.add_argument("--reference", type=Path, required=True)
    replay.add_argument("--engine", choices=("native", "warp"))
    replay.add_argument("--device")
    replay.add_argument("--out", type=Path, required=True)

    score = commands.add_parser("score", help="Score newly replayed states with the frozen carton protocol")
    score.add_argument("input", type=Path, help="Replay evidence directory")
    score.add_argument("--live", action="store_true", help="Score recorded live inference without independent replay credit")
    score.add_argument("--reference", type=Path, required=True)
    score.add_argument("--protocol", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        from .reference import prepare_carton

        result = prepare_carton(args.retarget_report, args.out).manifest
    elif args.command == "prepare-g2":
        from .joint_replay import prepare_g2

        result = prepare_g2(args.scene, args.reference, args.initial, args.airborne, args.baseline,
                           args.subdivide, args.out)
    elif args.command == "replay-g2":
        from .joint_replay import replay_g2

        result = replay_g2(args.input, args.out, engine=args.engine, device=args.device,
                          nconmax=args.nconmax, njmax=args.njmax, disable_noslip=args.disable_noslip)
    elif args.command == "train":
        from .reference import load_reference
        from .runner import load_train_cfg, train

        result = train([load_reference(path) for path in args.reference], load_train_cfg(args.config),
                       args.out, args.device, args.resume)
    elif args.command == "train-sac":
        from .reference import load_reference
        from .sac_runner import load_sac_cfg, train_sac

        result = train_sac([load_reference(path) for path in args.reference], load_sac_cfg(args.config),
                           args.out, args.device, args.resume)
    elif args.command == "infer":
        from .reference import load_reference
        from .runner import infer, load_train_cfg

        if args.run and args.config:
            parser.error("Checkpoint inference uses the task config from its run receipt")
        cfg = load_train_cfg(args.config) if args.config else None
        result = infer(load_reference(args.reference), args.out, args.device, args.run, cfg)
    elif args.command == "replay":
        result = _replay(args)
    else:
        result = _score(args)
    from supermimic_research.strict_json import scalar

    print(json.dumps(result, indent=2, default=scalar, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

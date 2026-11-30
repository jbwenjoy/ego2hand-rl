"""Prepare demonstrations, train policies, and verify simulated replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _evaluation_args(command):
    inputs = command.add_mutually_exclusive_group()
    inputs.add_argument("--reference", type=Path)
    inputs.add_argument("--scene", type=Path, help="Scene recipe for a task without demonstrations")
    command.add_argument("--robot-model", type=Path, help="External robot MJCF for a scene recipe")
    command.add_argument("--task", help="Defaults to the checkpoint or exported policy task")
    agent = command.add_mutually_exclusive_group(required=True)
    agent.add_argument("--run", type=Path, help="Trained PPO or SAC run")
    agent.add_argument("--policy", type=Path, help="Portable actor directory")
    agent.add_argument("--zero", action="store_true", help="Use zero actions as a baseline")
    command.add_argument("--config", type=Path, help="Task and scene configuration for the zero baseline")
    command.add_argument("--episodes", type=int, default=1)
    command.add_argument("--seed", type=int)
    command.add_argument("--device")
    command.add_argument("--out", type=Path, required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ego2hand", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tasks", help="List tasks available for training and inference")
    prepare = commands.add_parser("prepare", help="Compile and validate a portable demonstration bundle")
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument("--trajectory", type=Path, help="World-frame trajectory NPZ")
    source.add_argument("--retarget-report", type=Path, help="Import an existing HO-Cap retarget receipt")
    prepare.add_argument("--scene", type=Path, help="MJCF XML or MJB scene for a trajectory NPZ")
    prepare.add_argument("--layout", type=Path, help="Named model layout and wrist servo JSON")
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

    train = commands.add_parser("train", aliases=["train-sac"], help="Train a registered task")
    train.add_argument("--task", default="tracking")
    train.add_argument("--algorithm", choices=("ppo", "sac"))
    inputs = train.add_mutually_exclusive_group()
    inputs.add_argument("--reference", action="append", type=Path)
    inputs.add_argument("--scene", type=Path)
    train.add_argument("--robot-model", type=Path)
    train.add_argument("--backend", choices=("warp",))
    train.add_argument("--config", type=Path, help="Training TOML. Defaults to the task's selected algorithm configuration.")
    train.add_argument("--resume", type=Path)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--out", type=Path, required=True)

    infer = commands.add_parser("infer", help="Evaluate a policy in closed loop")
    _evaluation_args(infer)
    infer.add_argument("--backend", choices=("native", "warp", "isaac"))
    infer.add_argument("--isaac-experience", type=Path, help="Isaac Sim headless Kit experience")
    sim2sim = commands.add_parser("sim2sim", help="Compare closed-loop outcomes in Warp and native MuJoCo")
    _evaluation_args(sim2sim)

    replay = commands.add_parser("replay", help="Re-integrate substep controls in fresh physics")
    replay.add_argument("input", type=Path)
    replay.add_argument("--carton-archive", action="store_true", help="Input is the original data-only carton ZIP")
    replay.add_argument("--reference", type=Path, required=True)
    replay.add_argument("--engine", choices=("native", "warp"))
    replay.add_argument("--device")
    replay.add_argument("--out", type=Path, required=True)

    score = commands.add_parser("score", help="Score live or replayed states against a pick-and-place protocol")
    score.add_argument("input", type=Path, help="Replay evidence directory")
    score.add_argument("--live", action="store_true", help="Score recorded live inference without independent replay credit")
    score.add_argument("--reference", type=Path, required=True)
    score.add_argument("--protocol", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "tasks":
        from ego2hand_rl.tasks import task_names

        result = {"tasks": task_names()}
    elif args.command == "prepare":
        if args.trajectory:
            if args.scene is None or args.layout is None:
                parser.error("Preparing a trajectory requires --scene and --layout")
            from ego2hand_rl.data.prepare import prepare_reference

            result = prepare_reference(args.scene, args.trajectory, args.layout, args.out).manifest
        else:
            if args.scene is not None or args.layout is not None:
                parser.error("A retarget receipt already identifies its scene and layout")
            from ego2hand_rl.data.hocap import prepare_carton

            result = prepare_carton(args.retarget_report, args.out).manifest
    elif args.command == "prepare-g2":
        from ego2hand_rl.tasks.joint_replay import prepare_g2

        result = prepare_g2(args.scene, args.reference, args.initial, args.airborne, args.baseline,
                           args.subdivide, args.out)
    elif args.command == "replay-g2":
        from ego2hand_rl.tasks.joint_replay import replay_g2

        result = replay_g2(args.input, args.out, engine=args.engine, device=args.device,
                          nconmax=args.nconmax, njmax=args.njmax, disable_noslip=args.disable_noslip)
    elif args.command in ("train", "train-sac"):
        from ego2hand_rl.workflows import train as run_training

        result = run_training(args, parser)
    elif args.command in ("infer", "sim2sim"):
        from ego2hand_rl.workflows import evaluate

        result = evaluate(args, parser)
    elif args.command == "replay":
        from ego2hand_rl.data.reference import load_reference

        reference = load_reference(args.reference)
        if args.carton_archive:
            from ego2hand_rl.tasks.carton import replay_archive

            result = replay_archive(args.input, reference, args.out, engine=args.engine, device=args.device)
        else:
            from ego2hand_rl.envs.replay import replay_rollout

            result = replay_rollout(args.input, reference, args.out, engine=args.engine, device=args.device)
    else:
        from ego2hand_rl.data.reference import load_reference
        from ego2hand_rl.tasks.carton import score_recording

        result = score_recording(args.input, load_reference(args.reference), args.protocol, args.out, live=args.live)
    from ego2hand_rl.utils.json import scalar

    print(json.dumps(result, indent=2, default=scalar, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

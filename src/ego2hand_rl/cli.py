"""Prepare demonstrations, train policies, and verify simulated replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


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

    train = commands.add_parser("train", aliases=["train-sac"], help="Train a policy on one or more references")
    train.add_argument("--task", default="tracking")
    train.add_argument("--algorithm", choices=("ppo", "sac"))
    train.add_argument("--reference", action="append", type=Path, required=True)
    train.add_argument("--config", type=Path, help="Training TOML. Defaults to the task's selected algorithm configuration.")
    train.add_argument("--resume", type=Path)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--out", type=Path, required=True)

    infer = commands.add_parser("infer", help="Execute one complete or terminal rollout and record applied commands")
    infer.add_argument("--reference", type=Path, required=True)
    infer.add_argument("--task", help="Defaults to the checkpoint task or tracking for zero residual")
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
        from ego2hand_rl.data.reference import load_reference
        from ego2hand_rl.tasks import get_task

        if args.command == "train-sac" and args.algorithm == "ppo":
            parser.error("Use 'train --algorithm ppo' for PPO")
        task = get_task(args.task)
        refs = [load_reference(path) for path in args.reference]
        if args.algorithm == "sac" or args.command == "train-sac":
            from ego2hand_rl.rl.sac import load_sac_cfg, train_sac

            result = train_sac(refs, load_sac_cfg(args.config, task), args.out, args.device, args.resume, task=task)
        else:
            from ego2hand_rl.rl.config import load_train_cfg
            from ego2hand_rl.rl.ppo import train

            result = train(refs, load_train_cfg(args.config, task), args.out, args.device, args.resume, task=task)
    elif args.command == "infer":
        from ego2hand_rl.data.reference import load_reference
        from ego2hand_rl.rl.config import load_train_cfg
        from ego2hand_rl.rl.inference import infer
        from ego2hand_rl.tasks import get_task

        if args.run and args.config:
            parser.error("Checkpoint inference uses the task config from its run receipt")
        task = get_task(args.task) if args.task else None
        cfg = load_train_cfg(args.config, task) if args.config else None
        result = infer(load_reference(args.reference), args.out, args.device, args.run, cfg, task=task)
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

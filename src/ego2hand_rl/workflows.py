"""Resolve an experiment and dispatch its train or evaluation entry point."""

from dataclasses import replace
import json
from pathlib import Path
import tomllib

from ego2hand_rl.envs.backends import BackendCfg
from ego2hand_rl.tasks import get_task
from ego2hand_rl.tasks.run import reference_run, scene_run
from ego2hand_rl.utils.artifacts import verify_file_pin
from ego2hand_rl.utils.json import write_json


def _experiment(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open("rb") as stream:
        values = dict(tomllib.load(stream).get("experiment", {}))
    if unknown := values.keys() - {"scene", "robot_model", "backend", "nconmax", "njmax"}:
        raise ValueError(f"Unknown experiment options: {sorted(unknown)}")
    for key in ("scene", "robot_model"):
        if key in values:
            values[key] = path.parent / values[key]
    return values


def _backend(options: dict, engine: str | None) -> BackendCfg:
    settings = {key: options[key] for key in ("nconmax", "njmax") if key in options}
    return BackendCfg(engine or options.get("backend", "warp"), **settings)


def train(args, parser) -> dict:
    if args.command == "train-sac" and args.algorithm == "ppo":
        parser.error("Use 'train --algorithm ppo' for PPO")
    task = get_task(args.task)
    options = _experiment(args.config)
    backend = _backend(options, args.backend)
    if backend.engine != "warp":
        parser.error("Training uses --backend warp. Native MuJoCo is available for evaluation.")
    scene_path = args.scene or options.get("scene")
    robot_model = args.robot_model or options.get("robot_model")
    if task.load_scene is not None:
        if scene_path is None or args.reference:
            parser.error(f"Task {task.name!r} requires --scene or experiment.scene")
        job = scene_run(task, scene_path, robot_model, backend)
    else:
        if not args.reference or scene_path is not None or robot_model is not None:
            parser.error(f"Task {task.name!r} requires --reference")
        job = reference_run(task, args.reference)
    if args.algorithm == "sac" or args.command == "train-sac":
        from ego2hand_rl.rl.algorithms.sac import load_sac_cfg, train_sac

        return train_sac(job, load_sac_cfg(args.config, task), args.out, args.device, args.resume)
    from ego2hand_rl.rl.algorithms.ppo import train as train_ppo
    from ego2hand_rl.rl.config import load_train_cfg

    return train_ppo(job, load_train_cfg(args.config, task), args.out, args.device, args.resume)


def evaluate(args, parser) -> dict:
    from ego2hand_rl.rl.policy import read_policy

    receipt = json.loads((args.run / "run.json").read_bytes()) if args.run else {}
    folder = args.policy
    if "policy" in receipt:
        file = verify_file_pin({**receipt["policy"], "path": args.run / "policy/policy.json"})
        folder = file.parent
    manifest = read_policy(folder) if folder else {}
    saved_task = manifest.get("task", receipt.get("task"))
    if args.task and saved_task and args.task != saved_task:
        parser.error(f"The policy belongs to task {saved_task!r}")
    task = get_task(args.task or saved_task or "tracking")
    if (args.run or folder) and args.config:
        parser.error("Policy evaluation uses the task config in its saved manifest")
    if task.load_scene is None:
        if (args.command != "infer" or folder or not args.reference or args.scene or args.robot_model
                or args.backend not in (None, "warp") or args.episodes != 1 or args.seed is not None):
            parser.error("Tracking inference uses --reference and one Warp rollout. Use replay to re-integrate controls.")
        from ego2hand_rl.data.reference import load_reference
        from ego2hand_rl.rl.config import load_train_cfg
        from ego2hand_rl.rl.inference import infer

        cfg = load_train_cfg(args.config, task) if args.config else None
        return infer(load_reference(args.reference), args.out, args.device or "cuda:0", args.run, cfg, task=task)

    if task.evaluate is None or (args.run and not folder):
        parser.error(f"Task {task.name!r} needs an exported actor for closed-loop evaluation")
    if folder and manifest["policy_interface"] != task.policy_interface:
        parser.error("The policy interface does not match the task")
    options = _experiment(args.config)
    recipe = args.scene or options.get("scene")
    if recipe is None or args.reference:
        parser.error(f"Task {task.name!r} evaluation requires --scene")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if folder:
        cfg = task.config_type(**manifest["task_config"])
        backend = BackendCfg(**manifest["training_inputs"]["backend"])
    else:
        cfg = task.config_type()
        if args.config:
            with args.config.open("rb") as stream:
                cfg = task.config_type(**tomllib.load(stream).get("task", {}))
        backend = _backend(options, None)
    seed = args.seed if args.seed is not None else manifest.get("seed", 42)
    robot_model = args.robot_model or options.get("robot_model")

    if args.command == "infer":
        if args.backend is not None:
            backend = replace(backend, engine=args.backend)
        device = args.device or ("cuda:0" if backend.engine == "warp" else "cpu")
        job = scene_run(task, recipe, robot_model, backend)
        if backend.engine == "isaac":
            if args.isaac_experience is None:
                parser.error("Isaac evaluation requires --isaac-experience with a headless Kit file")
            from ego2hand_rl.envs.backends.isaac import isaac_session

            with isaac_session(args.isaac_experience):
                return task.evaluate(job, cfg, args.out, device, folder, manifest, seed, args.episodes)
        return task.evaluate(job, cfg, args.out, device, folder, manifest, seed, args.episodes)

    args.out.mkdir(parents=True, exist_ok=False)
    backends = {}
    for engine in ("warp", "native"):
        config = replace(backend, engine=engine)
        device = "cpu" if engine == "native" else (args.device or "cuda:0")
        job = scene_run(task, recipe, robot_model, config)
        backends[engine] = task.evaluate(job, cfg, args.out / engine, device, folder, manifest, seed, args.episodes)
    warp_cases = [(row["seed"], row["goal_wxyz"]) for row in backends["warp"]["episodes"]]
    native_cases = [(row["seed"], row["goal_wxyz"]) for row in backends["native"]["episodes"]]
    if warp_cases != native_cases:
        raise RuntimeError("The backend evaluations used different episode goals")
    report = dict(
        schema="ego2hand.sim2sim.v1", task=task.name, policy=backends["warp"]["policy"],
        seed=seed, episodes=args.episodes, scene=backends["warp"]["scene"],
        backends={name: {"metrics": data["metrics"], "physics": data["physics"]} for name, data in backends.items()},
    )
    write_json(args.out / "sim2sim.json", report)
    return report

"""Resolve experiments and dispatch training, inference or backend comparisons."""

from dataclasses import replace
import json
from pathlib import Path
import tomllib

from ego2hand_rl.envs.backends import BackendCfg
from ego2hand_rl.tasks import get_task
from ego2hand_rl.tasks.run import reference_run, scene_run
from ego2hand_rl.utils.artifacts import verify_file_pin
from ego2hand_rl.utils.json import write_json


def _recipe(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open("rb") as stream:
        recipe = tomllib.load(stream)
    options = recipe.get("experiment", {})
    if unknown := options.keys() - {"scene", "reference", "robot_model", "task", "algorithm", "backend", "nconmax", "njmax"}:
        raise ValueError(f"Unknown experiment options: {sorted(unknown)}")
    for key in ("scene", "robot_model"):
        if key in options:
            options[key] = path.parent / options[key]
    if "reference" in options:
        refs = options["reference"]
        options["reference"] = [path.parent / ref for ref in ([refs] if isinstance(refs, str) else refs)]
    return recipe


def _backend(options: dict, engine: str | None) -> BackendCfg:
    settings = {key: options[key] for key in ("nconmax", "njmax") if key in options}
    return BackendCfg(engine or options.get("backend", "warp"), **settings)


def train(args, parser) -> dict:
    from ego2hand_rl.rl.config import TrainCfg, training_values
    from ego2hand_rl.rl.training import RunOptions

    recipe = _recipe(args.config)
    experiment = recipe.get("experiment", {})
    algorithm = args.algorithm or experiment.get("algorithm", "ppo")
    if args.command == "train-sac":
        if args.algorithm == "ppo":
            parser.error("Use 'train --algorithm ppo' for PPO")
        algorithm = "sac"
    task = get_task(args.task or experiment.get("task", "tracking"))
    if algorithm not in task.algorithms:
        parser.error(f"Task {task.name!r} supports {', '.join(task.algorithms)}")
    backend = _backend(experiment, args.backend)
    if backend.engine != "warp":
        parser.error("Training requires the Warp backend")
    scene_path = args.scene or experiment.get("scene")
    references = args.reference or experiment.get("reference")
    robot_model = args.robot_model or experiment.get("robot_model")
    if task.load_scene is not None:
        if scene_path is None or references:
            parser.error(f"Task {task.name!r} requires --scene or experiment.scene")
        job = scene_run(task, scene_path, robot_model, backend)
    else:
        if not references or scene_path is not None or robot_model is not None:
            parser.error(f"Task {task.name!r} requires --reference or experiment.reference")
        job = reference_run(task, references)

    options = dict(recipe.get("run", {}))
    for name in ("checkpoint_every", "logger", "wandb_project", "action_diagnostics", "video_every", "onnx"):
        if (value := getattr(args, name)) is not None:
            options[name] = value
    launch = RunOptions(**options)
    values = recipe if args.config else training_values(None, task, algorithm)
    values = {**values, **{name: value for name in ("worlds", "iterations") if (value := getattr(args, name)) is not None}}
    video = None
    if launch.video_every:
        if task.load_scene and not task.record_scene_states:
            parser.error(f"Task {task.name!r} does not support periodic recorded evaluation")
        video = _training_video(job, scene_path, robot_model, references, backend, args.device)
    if algorithm == "sac":
        from ego2hand_rl.rl.algorithms.sac import SacCfg, train_sac

        return train_sac(job, SacCfg.from_values(values, task), args.out, args.device, args.resume,
                         options=launch, video=video)
    from ego2hand_rl.rl.algorithms.ppo import train as train_ppo

    return train_ppo(job, TrainCfg.from_values(values, task), args.out, args.device, args.resume,
                     options=launch, video=video)


def _training_video(job, scene, robot, references, backend, device):
    def record(checkpoint, out):
        from ego2hand_rl.envs.render import render_rollout
        from ego2hand_rl.rl.policy import read_policy

        actor = checkpoint / "policy"
        manifest = read_policy(actor)
        if scene:
            evaluation = scene_run(job.task, scene, robot, replace(backend, engine="native"))
            cfg = job.task.config_type(**manifest["task_config"])
            job.task.evaluate(evaluation, cfg, out, "cpu", actor, manifest, manifest["seed"], 1, record=True)
            render_rollout(out, out / "rollout.mp4")
        else:
            from ego2hand_rl.data.reference import load_reference
            from ego2hand_rl.rl.inference import infer

            reference = references[0]
            infer(load_reference(reference), out, device, None, None, task=job.task,
                  policy_folder=actor, manifest=manifest)
            render_rollout(out, out / "rollout.mp4", reference_path=reference)
    return record


def evaluate(args, parser) -> dict:
    from ego2hand_rl.rl.policy import read_policy
    from ego2hand_rl.rl.training import read_checkpoint

    checkpoint = read_checkpoint(args.run) if args.run else None
    receipt = checkpoint.receipt if checkpoint else {}
    folder = args.policy
    if "policy" in receipt:
        file = verify_file_pin({**receipt["policy"], "path": checkpoint.folder / "policy/policy.json"})
        folder = file.parent
    manifest = read_policy(folder) if folder else {}
    saved_task = manifest.get("task", receipt.get("task"))
    if args.task and saved_task and args.task != saved_task:
        parser.error(f"The policy belongs to task {saved_task!r}")
    recipe = _recipe(args.config)
    options = recipe.get("experiment", {})
    task = get_task(args.task or saved_task or options.get("task", "tracking"))
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if (args.run or folder) and args.config:
        parser.error("Policy evaluation uses the task config in its saved manifest")
    if folder and manifest["policy_interface"] != task.policy_interface:
        parser.error("The policy interface does not match the task")

    seed = args.seed if args.seed is not None else manifest.get("seed", 42)
    record = getattr(args, "record", False)
    benchmark = getattr(args, "benchmark", False)
    references = options.get("reference", [])
    if task.load_scene is None:
        reference = args.reference or (references[0] if len(references) == 1 else None)
        if (args.command != "infer" or not reference or args.scene or args.robot_model
                or args.backend not in (None, "warp") or args.episodes != 1 or benchmark):
            parser.error("Tracking inference uses one --reference and a Warp rollout")
        from ego2hand_rl.data.reference import load_reference
        from ego2hand_rl.rl.config import load_train_cfg
        from ego2hand_rl.rl.inference import infer

        cfg = load_train_cfg(args.config, task) if args.config else None
        return infer(load_reference(reference), args.out, args.device or "cuda:0", args.run, cfg, task=task,
                     policy_folder=folder, manifest=manifest, seed=args.seed)

    if task.evaluate is None or (args.run and not folder):
        parser.error(f"Task {task.name!r} needs an exported actor for closed-loop evaluation")
    scene = args.scene or options.get("scene")
    if scene is None or args.reference or references:
        parser.error(f"Task {task.name!r} evaluation requires --scene")
    if folder:
        cfg = task.config_type(**manifest["task_config"])
        backend = BackendCfg(**manifest["training_inputs"]["backend"])
    else:
        cfg = task.config_type(**recipe.get("task", {}))
        backend = _backend(options, None)
    robot_model = args.robot_model or options.get("robot_model")
    if args.command == "infer":
        if args.backend is not None:
            backend = replace(backend, engine=args.backend)
        _validate_eval_backend(task, backend.engine, parser)
        if record and (not task.record_scene_states or backend.engine != "native"):
            parser.error("Scene state recording requires a supported task and --backend native")
        if benchmark and (task.benchmark is None or record):
            parser.error(f"Task {task.name!r} has no benchmark for these options")
        device = args.device or ("cuda:0" if backend.engine == "warp" else "cpu")
        job = scene_run(task, scene, robot_model, backend)
        fn = task.benchmark if benchmark else task.evaluate
        kwargs = {"record": True} if record else {}
        if backend.engine == "isaac":
            if args.isaac_experience is None:
                parser.error("Isaac evaluation requires --isaac-experience with a headless Kit file")
            from ego2hand_rl.envs.backends.isaac import isaac_session

            with isaac_session(args.isaac_experience):
                return fn(job, cfg, args.out, device, folder, manifest, seed, args.episodes, **kwargs)
        return fn(job, cfg, args.out, device, folder, manifest, seed, args.episodes, **kwargs)

    for engine in ("warp", "native"):
        _validate_eval_backend(task, engine, parser)
    args.out.mkdir(parents=True, exist_ok=False)
    backends = {}
    for engine in ("warp", "native"):
        config = replace(backend, engine=engine)
        device = "cpu" if engine == "native" else (args.device or "cuda:0")
        job = scene_run(task, scene, robot_model, config)
        backends[engine] = task.evaluate(job, cfg, args.out / engine, device, folder, manifest, seed, args.episodes)
    keys = ("seed", *task.sim2sim_episode_keys)
    def conditions(result):
        return [{key: row[key] for key in keys} for row in result["episodes"]]

    warp_cases = conditions(backends["warp"])
    if warp_cases != conditions(backends["native"]) or len(warp_cases) != args.episodes:
        raise RuntimeError(f"The backend evaluations used different episode conditions for {keys}")
    report = dict(
        schema="ego2hand.sim2sim.v1", task=task.name, policy=backends["warp"]["policy"],
        seed=seed, episodes=args.episodes, scene=backends["warp"]["scene"], episode_conditions=warp_cases,
        backends={name: {"metrics": data["metrics"], "physics": data["physics"]} for name, data in backends.items()},
    )
    write_json(args.out / "sim2sim.json", report)
    return report


def _validate_eval_backend(task, engine, parser):
    if engine not in task.evaluation_backends:
        parser.error(f"Task {task.name!r} supports evaluation on {', '.join(task.evaluation_backends)}")

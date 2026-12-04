"""Shared seeded evaluation loop for the two cube tasks."""

import torch

from ego2hand_rl.rl.policy import load_policy
from ego2hand_rl.utils.json import write_json


@torch.inference_mode()
def evaluate_cube(job, cfg, output, device, policy, manifest, seed, episodes, *, record, schema,
                  begin, finish, measures, summary):
    env = job.make_env(1, device, cfg, seed=seed, training=False)
    actor = load_policy(policy, manifest, env.policy_contract(), device) if policy else None
    zero = torch.zeros_like(env.action)
    output.mkdir(parents=True, exist_ok=False)
    recorder = None
    if record:
        from ego2hand_rl.envs.render import SceneRecorder

        recorder = SceneRecorder(env.scene.model, output, env.scene.control_dt, env.physics.sim)
    results = []
    for episode in range(episodes):
        episode_seed = seed + episode
        env.rng.manual_seed(episode_seed)
        env.reset(env.ids)
        row = begin(env)
        history = []
        if recorder:
            recorder.capture()
        for step in range(1, cfg.horizon + 1):
            actions = actor(env.observations()) if actor is not None else zero
            _, done, metrics = env.advance(actions)
            history.append({key: metrics[key].item() for key in measures})
            if recorder:
                recorder.capture()
            if bool(done[0]):
                break
        final = {key: metrics[key].item() for key in ("success", "dropped", "time_outs", *measures)}
        row = finish(env, dict(seed=episode_seed, steps=step, **row), final, history)
        if recorder:
            row["recording"] = recorder.save(episode)
        results.append(row)
    report = dict(
        schema=schema, task=job.task.name, policy_interface=job.task.policy_interface, **job.inputs,
        device=device, policy=manifest["actor"] if actor is not None else None,
        physics=env.physics_report, seed=seed, episodes=results,
        metrics=dict(
            success_rate=sum(row["success"] for row in results) / episodes,
            drop_rate=sum(row["dropped"] for row in results) / episodes,
            timeout_rate=sum(row["timeout"] for row in results) / episodes,
            **{key: sum(row[field] for row in results) / episodes for key, field in summary.items()},
        ),
    )
    write_json(output / "evaluation.json", report)
    return report


def evaluate(*args, **kwargs):
    """Historical reorientation evaluator import."""
    from .reorient.evaluation import evaluate as reorient_evaluate

    return reorient_evaluate(*args, **kwargs)

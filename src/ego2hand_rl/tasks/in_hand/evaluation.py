"""Closed-loop reorientation evaluation with explicit seeded episodes."""

from pathlib import Path

import torch

from ego2hand_rl.rl.policy import load_policy
from ego2hand_rl.utils.json import write_json


@torch.inference_mode()
def evaluate(job, cfg, output: Path, device: str, policy: Path | None, manifest: dict, seed: int,
             episodes: int) -> dict:
    env = job.make_env(1, device, cfg, seed=seed, training=False)
    actor = load_policy(policy, manifest, env.policy_contract(), device) if policy else None
    zero = torch.zeros_like(env.action)
    results = []
    for episode in range(episodes):
        episode_seed = seed + episode
        env.rng.manual_seed(episode_seed)
        env.reset(env.ids)
        goal = env.goal[0].tolist()
        initial_angle = env.previous_error.item()
        minimum_angle = initial_angle
        for step in range(1, cfg.horizon + 1):
            actions = actor(env.observations()) if actor is not None else zero
            _, done, metrics = env.advance(actions)
            angle = metrics["angle_rad"].item()
            minimum_angle = min(minimum_angle, angle)
            if bool(done[0]):
                break
        results.append(dict(
            seed=episode_seed, goal_wxyz=goal, steps=step, initial_error_rad=initial_angle,
            final_error_rad=angle, min_error_rad=minimum_angle, displacement_m=metrics["displacement_m"].item(),
            success=bool(metrics["success"][0]), dropped=bool(metrics["dropped"][0]),
            timeout=bool(metrics["time_outs"][0]),
        ))
    report = dict(
        schema="ego2hand.reorient-eval.v1", task=job.task.name, policy_interface=job.task.policy_interface,
        **job.inputs, device=device, policy=manifest["actor"] if actor is not None else None,
        physics=env.physics_report, seed=seed, episodes=results,
        metrics=dict(success_rate=sum(row["success"] for row in results) / episodes,
                     drop_rate=sum(row["dropped"] for row in results) / episodes,
                     timeout_rate=sum(row["timeout"] for row in results) / episodes,
                     mean_final_error_rad=sum(row["final_error_rad"] for row in results) / episodes),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evaluation.json", report)
    return report

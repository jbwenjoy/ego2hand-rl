"""Closed-loop bottle evaluation and controlled size/position benchmarks."""

from dataclasses import replace

import torch

from ego2hand_rl.rl.policy import load_policy
from ego2hand_rl.utils.json import write_json


@torch.inference_mode()
def evaluate(job, cfg, output, device, policy, manifest, seed, episodes):
    env = job.make_env(1, device, cfg, seed=seed, training=False)
    results = []
    try:
        actor = load_policy(policy, manifest, env.policy_contract(), device) if policy else None
        b = env.runtime
        zero = torch.zeros((1, env.num_actions), device=device)
        for episode in range(episodes):
            episode_seed = seed + episode
            env.reset_episode(episode_seed)
            for step in range(1, cfg.horizon + 1):
                obs = env.get_observations()["policy"]
                actions = actor(obs) if actor is not None else zero
                _, _, done, _ = env.step(actions)
                if bool(done[0]):
                    break
            released = bool(b.released[0])
            results.append(dict(
                seed=episode_seed, steps=step, elapsed_sim_s=step * env.scene_spec.control_dt,
                release_time_s=b.release_step[0].item() * env.scene_spec.control_dt if released else None,
                success=bool(b.success[0]), released=released, dropped=bool(b.failed[0]),
                peak_turns=b.peak_turns[0].item(), cap_scale=b.cap_scale[0].item(), bottle_xy_m=b.offset_xy[0].tolist(),
            ))
        rate = lambda field: sum(row[field] for row in results) / episodes
        report = dict(
            schema="ego2hand.bottle-eval.v1", task=job.task.name, policy_interface=job.task.policy_interface,
            **job.inputs, device=device, policy=manifest["actor"] if actor is not None else None,
            physics=env.physics_report, seed=seed, episodes=results,
            metrics=dict(success_rate=rate("success"), release_rate=rate("released"), drop_rate=rate("dropped"),
                         mean_elapsed_sim_s=rate("elapsed_sim_s"), mean_peak_turns=rate("peak_turns"),
                         peak_turns=max(row["peak_turns"] for row in results)),
        )
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "evaluation.json", report)
        return report
    finally:
        env.close()


def benchmark(job, cfg, output, device, policy, manifest, seed, episodes):
    scale = (0.92, 1.08)
    xy = (0.008, 0.008)
    nominal = replace(cfg, cap_scale_range=(1.0, 1.0), bottle_xy_range_m=(0.0, 0.0))
    conditions = {
        "configured": cfg,
        "nominal": nominal,
        "cap_size": replace(nominal, cap_scale_range=scale),
        "bottle_xy": replace(nominal, bottle_xy_range_m=xy),
        "combined": replace(nominal, cap_scale_range=scale, bottle_xy_range_m=xy),
    }
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, condition in conditions.items():
        result = evaluate(job, condition, output / name, device, policy, manifest, seed, episodes)
        results[name] = dict(cap_scale_range=condition.cap_scale_range, bottle_xy_range_m=condition.bottle_xy_range_m,
                             **result["metrics"])
    report = dict(schema="ego2hand.bottle-benchmark.v1", task=job.task.name, episodes_per_condition=episodes,
                  seed=seed, conditions=results)
    write_json(output / "benchmark.json", report)
    return report

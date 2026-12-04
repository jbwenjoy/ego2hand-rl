"""Seeded closed-loop spin evaluation using the shared cube scene."""

from ego2hand_rl.tasks.in_hand.evaluation import evaluate_cube


def evaluate(job, cfg, output, device, policy, manifest, seed, episodes, *, record=False):
    def begin(env):
        return dict(axis_palm=list(cfg.axis_palm), target_speed_rad_s=cfg.target_speed_rad_s)

    def finish(env, row, metrics, history):
        active = max(0, len(history) - cfg.warmup_steps)
        measurements = history[cfg.warmup_steps:]
        return dict(
            **row, rotation_match_fraction=env.matched[0].item() / max(active, 1),
            longest_match_steps=env.longest[0].item(),
            mean_speed_rad_s=sum(m["angular_speed_rad_s"] for m in measurements) / max(active, 1),
            mean_off_axis_rad_s=sum(m["off_axis_rad_s"] for m in measurements) / max(active, 1),
            mean_speed_error_rad_s=sum(m["speed_error_rad_s"] for m in measurements) / max(active, 1),
            success=metrics["success"], dropped=metrics["dropped"], timeout=metrics["time_outs"],
        )

    return evaluate_cube(job, cfg, output, device, policy, manifest, seed, episodes, record=record,
                         schema="ego2hand.spin-eval.v1", begin=begin, finish=finish,
                         measures=("angular_speed_rad_s", "off_axis_rad_s", "speed_error_rad_s"),
                         summary={key: key for key in (
                             "rotation_match_fraction", "mean_speed_rad_s", "mean_off_axis_rad_s",
                             "mean_speed_error_rad_s",
                         )})

"""Seeded reorientation evaluation preserving the original pose metrics."""

from ..evaluation import evaluate_cube


def evaluate(job, cfg, output, device, policy, manifest, seed, episodes, *, record=False):
    def begin(env):
        return dict(goal_wxyz=env.goal[0].tolist(), initial_error_rad=env.previous_error.item())

    def finish(env, row, metrics, history):
        return dict(
            **row, final_error_rad=metrics["angle_rad"],
            min_error_rad=min(row["initial_error_rad"], *(m["angle_rad"] for m in history)),
            displacement_m=metrics["displacement_m"], success=metrics["success"],
            dropped=metrics["dropped"], timeout=metrics["time_outs"],
        )

    return evaluate_cube(job, cfg, output, device, policy, manifest, seed, episodes, record=record,
                         schema="ego2hand.reorient-eval.v1", begin=begin, finish=finish,
                         measures=("angle_rad", "displacement_m"),
                         summary={"mean_final_error_rad": "final_error_rad"})

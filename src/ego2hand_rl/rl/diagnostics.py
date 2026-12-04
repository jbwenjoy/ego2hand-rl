"""Optional training metrics for normalized action clipping."""

import torch
from rsl_rl.utils.log_writer import LogWriter
from torch.utils.tensorboard import SummaryWriter


class ActionDiagnostics:
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, actions):
        obs, rewards, dones, extras = self.env.step(actions)
        log = dict(extras.get("log", {}))
        log.update({
            "ActionBoundary/raw_abs_max": actions.abs().amax(),
            "ActionBoundary/applied_abs_max": actions.abs().amax().clamp_max(1),
            "ActionBoundary/clip_fraction": (actions.abs() > 1).float().mean(),
        })
        return obs, rewards, dones, {**extras, "log": log}


class MetricsWandbWriter(SummaryWriter, LogWriter):
    """Log scalar metrics to TensorBoard and an optional W&B run."""

    def __init__(self, log_dir, project_name):
        from pathlib import Path
        import wandb

        super().__init__(log_dir=log_dir, flush_secs=10)
        self.run = wandb.init(project=project_name, name=Path(log_dir).name, dir=log_dir)

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False):
        super().add_scalar(tag, scalar_value, global_step, walltime, new_style)
        self.run.log({tag: float(scalar_value)}, step=global_step)

    def store_config(self, env_cfg, train_cfg):
        pass

    def save_file(self, path):
        pass

    def save_model(self, model_path, it):
        pass

    def save_video(self, video, it):
        pass

    def stop(self):
        self.close()
        self.run.finish()

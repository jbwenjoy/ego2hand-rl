"""Manage progress and publish complete learner checkpoints at update boundaries."""

from dataclasses import asdict, dataclass
import json
from importlib.metadata import version
import platform
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

from ego2hand_rl.utils.artifacts import member_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json_atomic


@dataclass(frozen=True)
class RunOptions:
    checkpoint_every: int = 100
    logger: str = "tensorboard"
    wandb_project: str | None = None
    action_diagnostics: bool = False
    video_every: int = 0
    onnx: bool = False

    def __post_init__(self):
        if type(self.checkpoint_every) is not int or self.checkpoint_every < 1:
            raise ValueError("checkpoint_every must be a positive number of updates")
        if type(self.video_every) is not int or self.video_every < 0:
            raise ValueError("video_every must be a nonnegative number of updates")
        if self.logger not in ("tensorboard", "wandb") or (self.logger == "wandb" and not self.wandb_project):
            raise ValueError("Select TensorBoard or provide a W&B project")

    def video_due(self, update: int) -> bool:
        return self.video_every > 0 and update % self.video_every == 0

    def checkpoint_due(self, update: int, total: int, *, video: bool) -> bool:
        return update in (1, total) or update % self.checkpoint_every == 0 or (video and self.video_due(update))

    def writer(self):
        if self.logger == "wandb":
            return {"class_name": "ego2hand_rl.rl.diagnostics:MetricsWandbWriter", "project_name": self.wandb_project}
        return "tensorboard"


@dataclass(frozen=True)
class Checkpoint:
    folder: Path
    receipt: dict


def read_checkpoint(path: Path) -> Checkpoint:
    folder = path.resolve(strict=True)
    if folder.is_file():
        if folder.name not in ("model.pt", "run.json"):
            raise ValueError("Expected a run directory, checkpoint directory, model.pt or run.json")
        folder = folder.parent
    pointer = folder / "latest.json"
    if pointer.exists():
        latest = json.loads(pointer.read_bytes())
        iteration = latest["completed_iterations"]
        if latest.get("schema") != "ego2hand.latest.v1" or type(iteration) is not int or iteration < 1:
            raise ValueError("Invalid latest checkpoint pointer")
        root = folder / "checkpoints"
        folder = root / f"{iteration:08d}"
        receipt = verify_file_pin({**latest["receipt"], "path": folder / "run.json"})
    else:
        receipt = folder / "run.json"
    return Checkpoint(folder, json.loads(receipt.read_bytes()))


class TrainingRun:
    def __init__(self, output, *, config, algorithm, task, inputs, versions, code, device, options,
                 previous=None, gpu_count=1, segment_seed=None):
        self.output = output
        self.options = options
        self.config = config
        self.previous = previous
        receipt = previous.receipt if previous else {}
        self.prior_iterations = receipt.get("completed_iterations", 0)
        self.prior_steps = receipt.get("total_environment_steps", receipt.get("environment_steps", 0))
        # Old PPO receipts reported only their current segment.
        if previous and algorithm == "ppo" and "total_environment_steps" not in receipt:
            old = receipt["config"]
            self.prior_steps = self.prior_iterations * old["worlds"] * old["steps_per_world"]
        self.last_saved = self.prior_iterations
        self.started = perf_counter()
        self.output.mkdir(parents=True, exist_ok=False)
        self.checkpoints = self.output / "checkpoints"
        self.checkpoints.mkdir()
        packages = []
        if options.video_every:
            packages.extend(("imageio", "imageio-ffmpeg"))
        if options.onnx:
            packages.append("onnx")
        if options.logger == "wandb":
            packages.append("wandb")
        write_json_atomic(self.output / "launch.json", dict(
            schema="ego2hand.launch.v1", algorithm=algorithm, task=task.name, policy_interface=task.policy_interface,
            inputs=inputs, config=asdict(config), versions=versions, code=code, device=device,
            optional_versions={name: version(name) for name in packages},
            python=platform.python_version(), gpu_count=gpu_count, segment_seed=segment_seed, options=asdict(options),
            continuation_from=str(previous.folder) if previous else None,
            prior_iterations=self.prior_iterations, prior_environment_steps=self.prior_steps,
        ))

    def counters(self, completed: int) -> dict:
        steps = (completed - self.prior_iterations) * self.config.worlds * self.config.steps_per_world
        return dict(completed_iterations=completed, environment_steps=steps,
                    total_environment_steps=self.prior_steps + steps)

    def after_update(self, completed: int, save: Callable, video: Callable | None = None):
        local_update = completed - self.prior_iterations
        final = local_update == self.config.iterations
        counters = self.counters(completed)
        if self.options.checkpoint_due(local_update, self.config.iterations, video=video is not None):
            final_folder = self.checkpoints / f"{completed:08d}"
            with TemporaryDirectory(prefix=".staging-", dir=self.checkpoints) as temporary:
                staged = Path(temporary) / "checkpoint"
                staged.mkdir()
                receipt = save(staged, counters, final)
                write_json_atomic(staged / "run.json", receipt)
                staged.rename(final_folder)
            write_json_atomic(self.output / "latest.json", dict(
                schema="ego2hand.latest.v1", completed_iterations=completed,
                receipt=member_pin(final_folder / "run.json"),
            ))
            self.last_saved = completed
            if final:
                self._publish_final_compatibility_files(final_folder)
        write_json_atomic(self.output / "progress.json", dict(
            schema="ego2hand.progress.v1", **counters, elapsed_s=perf_counter() - self.started,
            checkpointed_iterations=self.last_saved, status="complete" if final else "running",
        ))
        if video is not None and self.options.video_due(local_update):
            video(final_folder, self.output / "videos" / f"{completed:08d}")

    def _publish_final_compatibility_files(self, folder):
        """Expose the final checkpoint at the historical run-level paths."""
        def link(source, target):
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)

        for source in sorted(folder.iterdir(), key=lambda p: p.name == "run.json"):
            target = self.output / source.name
            if source.is_dir():
                shutil.copytree(source, target, copy_function=link)
            else:
                link(source, target)

    def result(self) -> dict:
        return read_checkpoint(self.output).receipt


def learn_with_checkpoints(runner, updates: int, after_update: Callable):
    """Observe RSL-RL's one post-update log call and replace its model-only saves."""
    original_log, original_save = runner.logger.log, runner.save

    def log(**kwargs):
        after_update(kwargs["it"] + 1, original_save)
        original_log(**kwargs)

    runner.logger.log = log
    runner.save = lambda *args, **kwargs: None
    try:
        runner.learn(updates)
    except BaseException:
        if not hasattr(runner.logger, "abort_logging_writer"):
            runner.logger.stop_logging_writer()
        raise
    finally:
        runner.logger.log = original_log
        runner.save = original_save

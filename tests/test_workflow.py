from importlib.metadata import EntryPoints, version
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from ego2hand_rl.cli import main
from ego2hand_rl.tasks import TaskSpec


_ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def prepared(tmp_path):
    demo = runpy.run_path(str(_ROOT / "examples/make_demo.py"))
    inputs = tmp_path / "inputs"
    demo["make_demo"](inputs)
    bundle = tmp_path / "bundle"
    assert main(["prepare", "--trajectory", str(inputs / "trajectory.npz"), "--scene", str(inputs / "scene.xml"),
                 "--layout", str(inputs / "layout.json"), "--out", str(bundle)]) == 0
    return bundle


def test_generic_input_uses_named_bindings_and_clock(prepared):
    from ego2hand_rl.data.reference import load_reference

    reference = load_reference(prepared)
    assert reference.manifest["inputs"]["tip_reference"] == "model forward kinematics"
    assert reference.substeps == 10 and reference.frames.size == 16
    assert reference.tips.shape == (16, 1, 3)
    np.testing.assert_array_equal(reference.initial_qpos[reference.binding.object_pos], reference.object[0])


def test_builtin_defaults_match_the_explicit_training_templates():
    pytest.importorskip("mjlab")
    from ego2hand_rl.rl.config import load_train_cfg
    from ego2hand_rl.rl.algorithms.sac import load_sac_cfg

    assert load_train_cfg() == load_train_cfg(_ROOT / "configs/tracking/ppo.toml")
    assert load_sac_cfg() == load_sac_cfg(_ROOT / "configs/tracking/sac.toml")


def test_registered_task_runs_through_train_infer_and_replay(prepared, tmp_path, monkeypatch):
    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "5.4.2":
        pytest.skip("Run the PPO workflow under the locked training profile")
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from ego2hand_rl.envs.tracking import TrackingEnv
    from ego2hand_rl.rl.config import load_train_cfg
    from ego2hand_rl.tasks import tracking

    called = []

    def evaluate(env, actions, rate, load):
        called.append(env.training)
        reward, failed, log = tracking.evaluate(env, actions, rate, load)
        if env.training:
            log["reward_terms"] = {name: value * .5 for name, value in log["reward_terms"].items()}
        return reward * .5, failed, log

    def make_env(references, worlds, device, config, **kwargs):
        return TrackingEnv(references, worlds, device, config, observe=tracking.observations, evaluate=evaluate,
                           curriculum=config.curriculum, **kwargs)

    class Extension:
        name = "custom_tracking"

        def load(self):
            return TaskSpec(
                self.name, tracking.TrackingCfg, make_env, "custom_tracking.v1",
                training_defaults={"ppo": {"worlds": 2, "steps_per_world": 4, "iterations": 4, "task": {
                    "curriculum": {"stages": [
                        {"random_start_fraction": 0.0, "min_episodes": 2, "success_rate": 1.0},
                        {"random_start_fraction": 1.0, "start_progress": [.4, .8]},
                    ]},
                }}},
            )

    def find(**kw):
        return EntryPoints((Extension(),)) if kw.get("name") in (None, Extension.name) else EntryPoints(())

    monkeypatch.setattr("ego2hand_rl.tasks.entry_points", find)
    task = Extension().load()
    assert load_train_cfg(task=task).iterations == 4
    assert load_train_cfg(_ROOT / "configs/tracking/smoke.toml", task).task.curriculum is None
    output, resumed, rollout, replay = [tmp_path / name for name in ("train", "resumed", "rollout", "replay")]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train = ["train", "--algorithm", "ppo", "--task", Extension.name, "--reference", str(prepared), "--device", "cpu"]
        main([*train, "--out", str(output)])
        main([*train, "--resume", str(output), "--out", str(resumed)])
        main(["infer", "--reference", str(prepared), "--run", str(output), "--device", "cpu", "--out", str(rollout)])
        main(["replay", str(rollout), "--reference", str(prepared), "--out", str(replay)])
    finally:
        torch.set_num_threads(threads)
    checkpoint = read(output / "run.json")
    assert checkpoint["task"] == Extension.name and checkpoint["environment_steps"] == 32
    assert checkpoint["environment_progress"]["reset_curriculum"]["stage"] == 1
    assert read(resumed / "run.json")["environment_progress"]["reset_curriculum"]["stage"] == 1
    log_tags = EventAccumulator(str(output)).Reload().Tags()["scalars"]
    assert "EpisodeReward/position" in log_tags and "Curriculum/success_rate" in log_tags
    assert read(rollout / "rollout.json")["task"] == Extension.name
    assert set(called) == {True, False}
    metrics = read(replay / "replay.json")["metrics"]
    assert metrics["max_qpos_delta"] == metrics["max_qvel_delta"] == 0


def test_reward_terms_report_only_the_worlds_whose_episodes_ended(prepared):
    pytest.importorskip("mjlab")
    import torch

    from ego2hand_rl.data.reference import load_reference
    from ego2hand_rl.tasks.tracking import TrackingCfg, TrackingRewards, make_env

    reference = load_reference(prepared)
    cfg = TrackingCfg(random_start_fraction=0, rewards=TrackingRewards(action_cost=.4))
    env = make_env([reference], 2, "cpu", cfg, seed=3, training=True)
    env.frame[0] = len(reference.frames) - 2
    actions = torch.full_like(env.action, .5)
    _, reward, done, extras = env.step(actions)
    assert done.tolist() == [True, False]
    first = extras["log"]
    torch.testing.assert_close(first["EpisodeReward/action"], torch.tensor([-.1]))
    torch.testing.assert_close(sum(v for k, v in first.items() if k.startswith("EpisodeReward/")), reward[done])

    env.frame[:] = len(reference.frames) - 2
    _, _, done, extras = env.step(torch.zeros_like(actions))
    assert done.tolist() == [True, True]
    torch.testing.assert_close(extras["log"]["EpisodeReward/action"], torch.tensor([0., -.1]))


def test_sac_continuation_restores_course_and_partial_reward_sums(prepared, tmp_path):
    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "6.0.0":
        pytest.skip("Run the SAC workflow under the locked off-policy profile")
    import torch

    def train(name, iterations, resume=None):
        path = tmp_path / (name + ".toml")
        path.write_text(f'''seed = 42
worlds = 2
steps_per_world = 4
iterations = {iterations}
hidden_dims = [16, 16]
batch_size = 4
warmup_transitions = 4
return_steps = 2
replay_capacity = 16

[[task.curriculum.stages]]
random_start_fraction = 0.0
min_episodes = 2
success_rate = 1.0

[[task.curriculum.stages]]
random_start_fraction = 1.0
start_progress = [0.5, 0.9]
''', encoding="utf-8")
        output = tmp_path / name
        args = ["train", "--algorithm", "sac", "--reference", str(prepared), "--config", str(path),
                "--device", "cpu", "--out", str(output)]
        if resume:
            args += ["--resume", str(resume)]
        main(args)
        return output

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        whole = train("whole", 6)
        first = train("first", 4)
        assert read(first / "run.json")["environment_progress"]["reset_curriculum"]["stage"] == 1
        part = train("part", 2, first)
    finally:
        torch.set_num_threads(threads)
    for filename in ("model.pt", "replay.pt", "continuation.pt"):
        expected = torch.load(whole / filename, map_location="cpu", weights_only=True)
        actual = torch.load(part / filename, map_location="cpu", weights_only=True)
        if "schema" in expected:
            assert actual.pop("schema") == expected.pop("schema")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

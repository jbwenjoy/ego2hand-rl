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


def test_registered_task_runs_through_train_infer_and_replay(prepared, tmp_path, monkeypatch):
    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "5.4.2":
        pytest.skip("Run the PPO workflow under the locked training profile")
    import torch

    from ego2hand_rl.envs.tracking import TrackingEnv
    from ego2hand_rl.tasks import tracking

    called = []

    def evaluate(env, actions, rate, load):
        called.append(env.training)
        reward, failed, log = tracking.evaluate(env, actions, rate, load)
        return reward * .5, failed, log

    def make_env(references, worlds, device, config, **kwargs):
        return TrackingEnv(references, worlds, device, config, observe=tracking.observations, evaluate=evaluate, **kwargs)

    class Extension:
        name = "custom_tracking"

        def load(self):
            return TaskSpec(self.name, tracking.TrackingCfg, make_env, "custom_tracking.v1")

    def find(**kw):
        return EntryPoints((Extension(),)) if kw.get("name") in (None, Extension.name) else EntryPoints(())

    monkeypatch.setattr("ego2hand_rl.tasks.entry_points", find)
    output, rollout, replay = [tmp_path / name for name in ("train", "rollout", "replay")]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        main(["train", "--algorithm", "ppo", "--task", Extension.name, "--reference", str(prepared),
              "--config", str(_ROOT / "configs/tracking_smoke.toml"), "--device", "cpu", "--out", str(output)])
        main(["infer", "--reference", str(prepared), "--run", str(output), "--device", "cpu", "--out", str(rollout)])
        main(["replay", str(rollout), "--reference", str(prepared), "--out", str(replay)])
    finally:
        torch.set_num_threads(threads)
    checkpoint = read(output / "run.json")
    assert checkpoint["task"] == Extension.name and checkpoint["environment_steps"] == 16
    assert read(rollout / "rollout.json")["task"] == Extension.name
    assert set(called) == {True, False}
    metrics = read(replay / "replay.json")["metrics"]
    assert metrics["max_qpos_delta"] == metrics["max_qvel_delta"] == 0

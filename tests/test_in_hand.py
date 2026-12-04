"""Scene-driven tasks run through the ordinary training and evaluation CLI."""

from importlib.metadata import version
import json

import pytest

from ego2hand_rl.cli import main
from ego2hand_rl.tasks import task_names


@pytest.fixture
def custom_scene(tmp_path):
    (tmp_path / "scene.xml").write_text("""
<mujoco>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body name="palm" pos="0.1 0 .1">
      <body name="fingers">
        <joint name="a" range="-30 30" axis="0 1 0" damping=".01"/>
        <geom type="capsule" size=".01 .02"/>
        <body pos="0 0 .03">
          <joint name="b" range="-30 30" axis="0 1 0" damping=".01"/>
          <geom type="capsule" size=".01 .02"/>
        </body>
      </body>
    </body>
    <body name="item" pos="0 0 .03">
      <freejoint/>
      <geom type="box" size=".02 .02 .02" mass=".05"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="b" kp="5" ctrlrange="-.5 .5"/>
    <position joint="a" kp="5" ctrlrange="-.5 .5"/>
  </actuator>
</mujoco>
""", encoding="utf-8")
    scene = tmp_path / "recipe.toml"
    scene.write_text("""
mjcf = "scene.xml"
[robot]
id = "fixture_hand"
palm = "palm"
joints = ["a", "b"]
home = [0.04, -0.08]
[object]
body = "item"
position = [0, 0, 0.03]
[physics]
timestep = 0.002
substeps = 2
""", encoding="utf-8")
    return scene


def test_reorient_scene_resolves_named_targets_on_native(custom_scene):
    torch = pytest.importorskip("torch")
    from ego2hand_rl.envs.backends import BackendCfg
    from ego2hand_rl.tasks import get_task

    assert "in_hand.reorient" in task_names()
    task = get_task("in_hand.reorient")
    scene = task.load_scene(custom_scene)
    cfg = task.config_type(horizon=1, hold_steps=1)
    env = task.make_env(scene, 1, "cpu", cfg, backend=BackendCfg("native"), seed=23, training=False)
    command = torch.tensor([[0.5, -0.5]])
    _, done, outcome = env.advance(command)
    assert done.item() and outcome["time_outs"].item()
    assert not outcome["dropped"].item()
    # Policy order is a, b. This XML uses the opposite order for its drives.
    controller = env.policy_contract()["actions"]
    assert controller["joints"] == ["a", "b"]
    assert list(env.physics.sim.data.ctrl) == pytest.approx([-0.255, 0.215])


def test_ppo_export_runs_same_seeded_task_on_both_backends(custom_scene, tmp_path):
    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "5.4.2":
        pytest.skip("Run the PPO smoke under the on-policy profile")
    cfg = tmp_path / "train.toml"
    cfg.write_text(f"""
worlds = 2
steps_per_world = 4
iterations = 1
[experiment]
scene = "{custom_scene.name}"
[task]
horizon = 4
hold_steps = 2
""", encoding="utf-8")
    run = tmp_path / "run"
    result = tmp_path / "evaluation"
    assert main(["train", "--task", "in_hand.reorient", "--config", str(cfg), "--device", "cpu",
                 "--out", str(run)]) == 0
    checkpoint = json.loads((run / "run.json").read_bytes())
    assert checkpoint["environment_steps"] == 8 and checkpoint["schema"] == "ego2hand.ppo.v2"
    assert "references" not in checkpoint
    assert main(["sim2sim", "--policy", str(run / "policy"), "--scene", str(custom_scene),
                 "--episodes", "2", "--seed", "99", "--device", "cpu", "--out", str(result)]) == 0
    warp = json.loads((result / "warp/evaluation.json").read_bytes())
    native = json.loads((result / "native/evaluation.json").read_bytes())
    assert warp["policy"] == native["policy"] and warp["policy"]["bytes"] > 0
    assert warp["physics"]["engine"] == "warp" and native["physics"]["engine"] == "native"
    assert [(x["seed"], x["goal_wxyz"]) for x in warp["episodes"]] == [
        (x["seed"], x["goal_wxyz"]) for x in native["episodes"]
    ]


def test_sac_continues_scene_task_with_episode_state(custom_scene, tmp_path):
    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "6.0.0":
        pytest.skip("Run SAC in its isolated profile")
    config = tmp_path / "sac.toml"
    config.write_text(f"""
worlds = 2
steps_per_world = 4
iterations = 1
hidden_dims = [16, 16]
updates_per_iteration = 1
batch_size = 4
warmup_transitions = 8
return_steps = 1
replay_capacity = 32
[experiment]
scene = "{custom_scene.name}"
[task]
horizon = 3
hold_steps = 2
""", encoding="utf-8")
    command = ["train", "--algorithm", "sac", "--task", "in_hand.reorient", "--config", str(config),
               "--device", "cpu"]
    first, second = tmp_path / "first", tmp_path / "second"
    assert main([*command, "--out", str(first)]) == 0
    assert main([*command, "--resume", str(first), "--out", str(second)]) == 0
    receipt = json.loads((second / "run.json").read_bytes())
    assert receipt["schema"] == "ego2hand.sac.v2" and receipt["environment_steps"] == 8
    assert receipt["total_environment_steps"] == 16
    assert receipt["critic_updates"] > 0
    assert (second / "policy/actor.pt").is_file()


def test_spin_matches_conditions_and_does_not_terminate_on_match(custom_scene, tmp_path):
    pytest.importorskip("mjlab")
    import torch

    from ego2hand_rl.envs.backends import BackendCfg
    from ego2hand_rl.tasks import get_task
    from ego2hand_rl.utils.quaternion import multiply

    task = get_task("in_hand.spin")
    backend = BackendCfg(engine="native")
    scene = task.load_scene(custom_scene, None, engine="native")
    cfg = task.config_type(horizon=6, warmup_steps=1, hold_steps=2, target_speed_rad_s=-2.0)
    env = task.make_env(scene, 1, "cpu", cfg, backend=backend, seed=13, training=False)
    original = env.physics.advance

    def rotate_at_target(targets):
        rotation = env.physics.palm_orientation
        from ego2hand_rl.utils.quaternion import rotate

        axis = rotate(rotation, env.axis)
        angle = torch.tensor(cfg.target_speed_rad_s * scene.control_dt / 2)
        delta = torch.cat((angle.cos()[None], axis * angle.sin()))
        state = env.physics.sim.data
        q = torch.tensor(state.qpos[-4:], dtype=delta.dtype)
        original(targets)
        state.qpos[-4:] = multiply(delta, q).numpy()
        env.physics.sim.finish_interval()

    env.physics.advance = rotate_at_target
    for step in range(1, cfg.horizon + 1):
        _, done, metrics = env.advance(torch.zeros_like(env.action))
        assert bool(done[0]) == (step == cfg.horizon)
        assert bool(metrics["success"][0]) == (step >= cfg.warmup_steps + cfg.hold_steps)
    config = tmp_path / "spin.toml"
    config.write_text(
        f'[experiment]\ntask = "in_hand.spin"\nscene = "{custom_scene.name}"\n'
        '[task]\nhorizon = 6\nwarmup_steps = 1\nhold_steps = 2\ntarget_speed_rad_s = -2.0\n',
        encoding="utf-8",
    )
    out = tmp_path / "cross"
    assert main(["sim2sim", "--zero", "--config", str(config),
                 "--episodes", "2", "--device", "cpu", "--out", str(out)]) == 0
    conditions = json.loads((out / "sim2sim.json").read_bytes())["episode_conditions"]
    assert conditions == [{"seed": seed, "axis_palm": [0, 0, 1], "target_speed_rad_s": -2.0} for seed in (42, 43)]


def test_ppo_resumes_from_complete_checkpoint_after_interrupted_publish(custom_scene, tmp_path, monkeypatch):
    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "5.4.2":
        pytest.skip("Run PPO in the pinned RSL-RL 5 profile")
    from ego2hand_rl.rl.training import read_checkpoint
    import ego2hand_rl.rl.algorithms.ppo as ppo

    config = tmp_path / "ppo.toml"
    recipe = (f'worlds = 2\nsteps_per_world = 4\niterations = 3\n[experiment]\ntask = "in_hand.reorient"\n'
              f'scene = "{custom_scene.name}"\n[task]\nhorizon = 6\nhold_steps = 2\n')
    config.write_text(recipe, encoding="utf-8")
    command = ["train", "--config", str(config), "--device", "cpu", "--checkpoint-every", "1"]
    first, second = tmp_path / "interrupted", tmp_path / "continued"
    export = ppo.export_policy

    def interrupted(*args, **kwargs):
        if export.calls == 1:
            raise KeyboardInterrupt
        export.calls += 1
        return export(*args, **kwargs)

    export.calls = 0
    with monkeypatch.context() as patch:
        patch.setattr(ppo, "export_policy", interrupted)
        with pytest.raises(KeyboardInterrupt):
            main([*command, "--out", str(first)])
    assert not (first / "run.json").exists()
    checkpoint = read_checkpoint(first)
    assert checkpoint.receipt["completed_iterations"] == 1
    assert sorted(path.name for path in (first / "checkpoints").iterdir()) == ["00000001"]

    config.write_text(recipe.replace("horizon = 6", "horizon = 7"), encoding="utf-8")
    assert main([*command, "--iterations", "2", "--worlds", "1",
                 "--resume", str(checkpoint.folder / "model.pt"), "--out", str(second)]) == 0
    receipt = read_checkpoint(second).receipt
    assert receipt["completed_iterations"] == 3
    assert receipt["environment_steps"] == 8 and receipt["total_environment_steps"] == 16
    config.write_text(recipe + "action_scale_rad = 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fixed settings"):
        main([*command, "--resume", str(first), "--out", str(tmp_path / "bad-resume")])

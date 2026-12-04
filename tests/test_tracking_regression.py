"""Run against the frozen, locally held migration artifacts.

Set EGO2HAND_REGRESSION_INPUTS to the input manifest described in the validation guide.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from ego2hand_rl.cli import main


@pytest.fixture(scope="module")
def inputs():
    path = os.environ.get("EGO2HAND_REGRESSION_INPUTS")
    if not path:
        pytest.skip("Set EGO2HAND_REGRESSION_INPUTS to run artifact-backed regressions")
    return json.loads(Path(path).read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def cli(command, *args):
    assert main([command, *map(str, args)]) == 0


def carton_score(inputs, folder, output, *, live=False):
    args = ["--live"] if live else []
    protocol = Path(__file__).resolve().parents[1] / "configs/evaluation/hocap_carton.json"
    cli("score", folder, *args, "--reference", inputs["carton_reference"], "--protocol",
        protocol, "--out", output)
    return read(output)


def carton_archive(inputs):
    return Path(inputs["legacy_root"]) / (
        "runs/hocap_carton_table_margin_sensitivity_v1/export/Wuji-HOCap-carton-replay.zip"
    )


@pytest.mark.skipif(sys.platform != "win32", reason="This native MuJoCo baseline was recorded on Windows")
def test_native_carton_archive_exact(inputs, tmp_path):
    cli("replay", carton_archive(inputs), "--carton-archive", "--reference", inputs["carton_reference"],
        "--out", tmp_path / "replay")
    result = carton_score(inputs, tmp_path / "replay", tmp_path / "score.json")
    metrics = result["metrics"]
    assert metrics["max_qpos_delta"] == metrics["max_qvel_delta"] == 0
    assert metrics["position_rms_mm"] == pytest.approx(6.59567334510656, abs=1e-9)
    assert result["passed_numeric_development_gates"]


def test_cpu_warp_carton_passes_with_feedback_and_independent_replay(inputs, tmp_path):
    pytest.importorskip("mjlab")
    ref = inputs["carton_reference"]
    cli("infer", "--zero", "--reference", ref, "--device", "cpu", "--out", tmp_path / "live")
    live = carton_score(inputs, tmp_path / "live", tmp_path / "live.json", live=True)
    assert live["passed_physical_gates"]
    assert not live["passed_numeric_development_gates"]
    cli("replay", tmp_path / "live", "--reference", ref, "--out", tmp_path / "replay")
    independent = carton_score(inputs, tmp_path / "replay", tmp_path / "independent.json")
    assert independent["passed_numeric_development_gates"]
    assert independent["metrics"]["supported_airborne_intervals"] == 51
    assert independent["metrics"]["max_qpos_delta"] == independent["metrics"]["max_qvel_delta"] == 0
    assert live["metrics"]["position_rms_mm"] == independent["metrics"]["position_rms_mm"]


def test_cpu_warp_carton_old_low_level_controls_are_a_negative_case(inputs, tmp_path):
    pytest.importorskip("mjlab")
    cli("replay", carton_archive(inputs), "--carton-archive", "--reference", inputs["carton_reference"],
        "--engine", "warp", "--device", "cpu", "--out", tmp_path / "replay")
    result = carton_score(inputs, tmp_path / "replay", tmp_path / "score.json")
    assert result["metrics"]["frames"] == 141
    assert not result["gates"]["position"]
    assert not result["gates"]["recorded_command_replay"]


@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.skipif(sys.platform != "win32", reason="This native MuJoCo baseline was recorded on Windows")
def test_native_g2_exact_at_both_timestep_settings(inputs, tmp_path, factor):
    output = tmp_path / "replay"
    cli("replay-g2", inputs["g2_bundles"][str(factor)], "--out", output)
    baseline = Path(inputs["legacy_root"]) / f"runs/contact_timestep_closeout_v1/coffee_{factor}"
    report = read(output / "replay.json")
    expected = read(baseline.with_suffix(".json"))
    assert report["base_command_sha256"] == expected["command_sha256"]
    assert report["metrics"]["max_qpos_delta"] == 0
    assert report["metrics"]["supported_high"] == expected["supported_high"] == 49
    assert report["metrics"]["release_last_three"] and expected["release_last_three"]
    with np.load(baseline.with_suffix(".npz")) as old, np.load(output / "evidence.npz") as new:
        np.testing.assert_array_equal(new["qpos"], old["qpos"])
        np.testing.assert_allclose(new["forces_bw"], old["forces_bw"], atol=1e-12, rtol=0)


@pytest.mark.parametrize("factor", [1, 2])
def test_g2_warp_requires_explicit_noslip_ablation_and_preserves_stages(inputs, tmp_path, factor):
    from importlib.metadata import version

    pytest.importorskip("mjlab")
    if version("mujoco-warp") != "3.11.0":
        pytest.skip("This incompatibility regression is pinned to MuJoCo Warp 3.11.0")
    args = (inputs["g2_bundles"][str(factor)], "--engine", "warp", "--device", "cpu")
    with pytest.raises(NotImplementedError, match="noslip"):
        cli("replay-g2", *args, "--out", tmp_path / "strict")
    output = tmp_path / "ablation"
    cli("replay-g2", *args, "--disable-noslip", "--out", output)
    report = read(output / "replay.json")
    result = report["metrics"]
    assert report["noslip_iterations"] == {"archived": 5, "applied": 0}
    assert result["supported_high"] == result["high"] == 49
    assert result["release_last_three"]


def test_first_develop_ppo_checkpoint_still_emits_same_cpu_rollout(inputs, tmp_path):
    require_rsl5()
    cli("infer", "--reference", inputs["ppo_reference"], "--run", inputs["ppo_run"], "--device", "cpu",
        "--out", tmp_path / "rollout")
    with np.load(inputs["ppo_v1_controls"]) as old, np.load(tmp_path / "rollout/controls.npz") as new:
        for key in old.files:
            np.testing.assert_array_equal(new[key], old[key], err_msg=key)


def test_first_develop_ppo_checkpoint_continues_with_same_update(inputs, tmp_path):
    require_rsl5()
    import torch

    output = tmp_path / "continuation"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cli("train", "--reference", inputs["ppo_reference"], "--resume", inputs["ppo_resume_run"],
            "--config", inputs["ppo_resume_config"], "--device", "cpu", "--out", output)
    finally:
        torch.set_num_threads(threads)
    expected = torch.load(inputs["ppo_v1_continuation_state"], map_location="cpu", weights_only=True)
    actual = torch.load(output / "model.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def require_rsl6():
    from importlib.metadata import version

    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "6.0.0":
        pytest.skip("Run this regression with the isolated SAC profile")


def require_rsl5():
    from importlib.metadata import version

    pytest.importorskip("mjlab")
    if version("rsl-rl-lib") != "5.4.2":
        pytest.skip("The archived PPO checkpoint uses RSL-RL 5.4.2")


def test_sac_replay_uses_pre_reset_terminal_observation(inputs):
    require_rsl6()
    import torch

    from ego2hand_rl.data.reference import load_reference
    from ego2hand_rl.rl.algorithms.sac import SacCfg, replay_state, sac_runner
    from ego2hand_rl.tasks.tracking import TrackingCfg, make_env

    ref = load_reference(Path(inputs["ppo_reference"]))
    task = TrackingCfg(random_start_fraction=0.0)
    cfg = SacCfg(task=task, worlds=2, steps_per_world=4, iterations=1, warmup_transitions=4,
                 hidden_dims=(32, 32), batch_size=4, replay_capacity=16)
    env = make_env([ref], cfg.worlds, "cpu", cfg.task, seed=cfg.seed, training=True)
    env.frame[0] = len(ref.frames) - 2
    runner = sac_runner(env, cfg, None, "cpu")
    with torch.inference_mode():
        obs = env.get_observations()
        action = runner.alg.act(obs)
        post_reset_obs, rewards, dones, extras = env.step(action)
        runner.alg.process_env_step(post_reset_obs, rewards, dones, extras)
    assert dones.tolist() == [True, False]
    buffer = replay_state(runner.alg.storage)
    terminal_obs = extras["final_obs"]["policy"][0]
    assert terminal_obs[0].item() == 1.0
    assert post_reset_obs["policy"][0, 0].item() == 0.0
    torch.testing.assert_close(buffer["next_observations"]["policy"][0, 0], terminal_obs, rtol=0, atol=0)


def test_sac_updates_and_reloads_policy_with_replay_evidence(inputs, tmp_path):
    require_rsl6()
    import torch

    recipe = tmp_path / "smoke.toml"
    recipe.write_text(
        "worlds=4\nsteps_per_world=4\niterations=3\nhidden_dims=[32,32]\n"
        "warmup_transitions=8\nbatch_size=8\nupdates_per_iteration=2\nreplay_capacity=128\n"
        "[task]\nrandom_start_fraction=0.0\n", encoding="utf-8",
    )
    ref = inputs["ppo_reference"]
    run = tmp_path / "run"
    cli("train", "--algorithm", "sac", "--reference", ref, "--config", recipe, "--device", "cpu", "--out", run)
    receipt = read(run / "run.json")
    assert receipt["environment_steps"] == receipt["replay_transitions"] == 48
    assert receipt["critic_updates"] == 6
    buffer = torch.load(run / "replay.pt", map_location="cpu", weights_only=True)
    assert buffer["actions"].shape == (12, 4, 26)
    assert buffer["next_observations"]["policy"].shape[:2] == (12, 4)
    assert torch.isfinite(buffer["rewards"]).all()
    cli("infer", "--reference", ref, "--run", run, "--device", "cpu", "--out", tmp_path / "live")
    cli("replay", tmp_path / "live", "--reference", ref, "--out", tmp_path / "replay")
    metrics = read(tmp_path / "replay/replay.json")["metrics"]
    assert metrics["max_qpos_delta"] == metrics["max_qvel_delta"] == 0


@pytest.mark.parametrize("imagination", [False, True])
def test_sac_resume_preserves_warmup_and_wrapped_replay(inputs, tmp_path, imagination):
    require_rsl6()
    import torch

    def run(tag, iterations, previous=None):
        config = tmp_path / f"{tag}.toml"
        recipe = (
            f"worlds=2\nsteps_per_world=3\niterations={iterations}\nhidden_dims=[16,16]\n"
            "warmup_transitions=8\nbatch_size=4\nupdates_per_iteration=2\nreplay_capacity=14\n"
            "[task]\nrandom_start_fraction=1.0\nmax_object_error_m=0.01\n"
        )
        if imagination:
            recipe += "[imagination]\nhistory=3\nfit_horizon=2\nhorizon=2\nbatch=4\nwidth=8\nevery=1\nmodel_warmup=1\n"
        config.write_text(recipe, encoding="utf-8")
        out = tmp_path / tag
        args = ("--resume", previous) if previous else ()
        cli("train", "--algorithm", "sac", "--reference", inputs["ppo_reference"], "--config", config,
            "--device", "cpu", "--out", out, *args)
        return out

    whole = run("whole", 5)
    warmup = run("warmup", 1)
    assert read(warmup / "run.json")["critic_updates"] == 0
    wrapped = run("wrapped", 2, warmup)
    replay = torch.load(wrapped / "replay.pt", map_location="cpu", weights_only=True)
    assert replay["occupied_steps"] == 7 and replay["write_index"] == 2
    assert bool(replay["dones"].any())
    resumed = run("resumed", 2, wrapped)
    for file in ("model.pt", "replay.pt", "continuation.pt"):
        a, b = [torch.load(path / file, map_location="cpu", weights_only=True) for path in (whole, resumed)]
        if "schema" in a:
            assert a.pop("schema") == b.pop("schema")
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    receipt = read(resumed / "run.json")
    assert receipt["environment_steps"] == 12
    assert receipt["total_environment_steps"] == 30
    if imagination:
        assert receipt["imagination"]["model_updates"] == 13
        assert receipt["imagination"]["actor_updates"] > 0


@pytest.mark.skipif(os.environ.get("EGO2HAND_GPU_REGRESSION") != "1", reason="Opt-in asserts CUDA task gates")
def test_gpu_warp_carton_feedback_behavior(inputs, tmp_path):
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available(), "EGO2HAND_GPU_REGRESSION requires a CUDA device"
    recipe = tmp_path / "gpu-carton.toml"
    recipe.write_text("[task]\nnconmax=512\nnjmax=1536\n", encoding="utf-8")
    cli("infer", "--zero", "--config", recipe, "--reference", inputs["carton_reference"],
        "--device", "cuda:0", "--out", tmp_path / "live")
    result = carton_score(inputs, tmp_path / "live", tmp_path / "live.json", live=True)
    assert result["passed_physical_gates"]
    assert result["metrics"]["supported_airborne_intervals"] == 51
    assert not result["passed_numeric_development_gates"]

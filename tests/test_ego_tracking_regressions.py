"""Run against the frozen, locally held migration artifacts.

Set EGO2HAND_REGRESSION_INPUTS to the input manifest described in the migration
notes. Small procedural tests are in test_ego_tracking_contract.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from supermimic_research.tasks.ego_tracking.cli import main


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
    cli("score", folder, *args, "--reference", inputs["carton_reference"], "--protocol",
        Path(inputs["legacy_root"]) / "configs/hocap_carton_evaluation.json", "--out", output)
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


def _whiteboard_fixture(inputs, tmp_path, case, *, migrated=False):
    root = Path(__file__).resolve().parents[1]
    legacy = Path(inputs["legacy_root"])
    overlay = inputs.get("flash_newton15_overlay")
    if migrated and overlay is None:
        pytest.skip("The Newton 1.5.2 compatibility profile is not configured")
    paths = [overlay, str(root / "src")] if migrated else [str(root / "src")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths),
               V2D_ASSETS_DIR=str(legacy / "runs/multiskill_oakink_compact_v1/physical/assets"))
    output = tmp_path / "wipe"
    window = ["--contact-window", "115", "119"] if case == "wipe-corrected" else []
    completed = subprocess.run(
        [inputs["flash_python"], "-B", str(root / "tools/check_ego_tracking_legacy.py"), case,
         "--legacy-root", str(legacy), "--out", str(output),
         "--physics-profile", "warp311" if migrated else "legacy", *window],
        env=env, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    if window:
        contacts = read(output / "contact-window.json")
        with np.load(output / "wipe_corrected.npz", allow_pickle=False) as signals:
            digits = np.asarray(contacts["palm_thumb_to_little_normal_load_bw"])
            assert digits.shape == (4, 6)
            # The two paths sum individual float32 contact loads in different orders.
            np.testing.assert_allclose(digits.sum(1), signals["hand"][115:119], atol=2e-6, rtol=0)
    return output


@pytest.mark.skipif(sys.platform != "linux", reason="The frozen FlashCHORD checkpoint uses the WSL environment")
@pytest.mark.parametrize("case", ["wipe", "wipe-bridge", "wipe-corrected"])
def test_frozen_whiteboard_replay(inputs, tmp_path, case):
    output = _whiteboard_fixture(inputs, tmp_path, case)
    if case == "wipe-bridge":
        bridge = read(output / "bridge.json")
        assert bridge["substeps"] == 5040
        assert bridge["pre_step_exact"] and bridge["post_step_exact"]
        assert bridge["object_applied_force_zero"]
    if case == "wipe-corrected":
        result = read(output / "wipe_corrected.json")
        assert result["control_intervals"] == result["first_terminal_event"]["interval"] == 163
        assert result["dual_loaded_before_terminal"] == 18
        assert result["forward"]["directional_progress"] > 0
        assert result["reversal"]["directional_progress"] < 0


@pytest.mark.skipif(sys.platform != "linux", reason="Newton 1.5.2 compatibility uses the WSL environment")
@pytest.mark.parametrize("case", ["wipe", "wipe-bridge", "wipe-corrected"])
def test_migrated_whiteboard_replay(inputs, tmp_path, case):
    output = _whiteboard_fixture(inputs, tmp_path, case, migrated=True)
    report = read(output / "warp311.json")
    assert report["packages"]["mujoco-warp"] == "3.11.0"
    assert report["packages"]["newton"] == "1.5.2"
    if case == "wipe":
        assert set(report["cases"]) == {"wipe_1", "wipe_2"}
        for row in report["cases"].values():
            assert row["migrated"]["simulated_steps"] == row["original"]["simulated_steps"]
            assert row["migrated"]["supported"] > 0
    elif case == "wipe-bridge":
        bridge = read(output / "bridge.json")
        assert bridge["substeps"] == 5040
        assert bridge["pre_step_exact"] and bridge["post_step_exact"]
        assert bridge["object_applied_force_zero"]
    else:
        result = report["cases"]["corrected"]
        assert result["control_intervals"] == 163 and result["source_work_intervals"] == 284
        assert result["first_terminal_event"]["interval"] < result["forward"]["intervals"][0]
        assert result["dual_loaded_before_terminal"] == 0


@pytest.mark.skipif(sys.platform != "linux", reason="The FlashCHORD training stack uses WSL")
def test_migrated_flashsac_trains_with_imagination(inputs, tmp_path):
    overlay, upstream = inputs.get("flash_newton15_overlay"), inputs.get("flash_upstream")
    if overlay is None or upstream is None:
        pytest.skip("Configure both the Newton compatibility overlay and the frozen upstream checkout")
    root = Path(__file__).resolve().parents[1]
    legacy = Path(inputs["legacy_root"])
    assets = legacy / "runs/multiskill_oakink_compact_v1/physical/assets"
    reference = assets / ("human_motion_data/oakink2/processed/sequence_id=whiteboard_A002_ed3a/"
                          "robot_name=wuji_hand2/data.parquet")
    output = tmp_path / "hybrid"
    command = [inputs["flash_python"], "-B", str(root / "tools/run_wuji_multiref_flashsac.py"), "train",
               "--out", str(output), "--steps", "24", "--worlds-per-reference", "2", "--upstream", upstream,
               "--assets", str(legacy / "runs/flashchord_wuji_asset_v1"), "--parquet", str(reference),
               "--evaluation-adaptation", "--physics-profile", "warp311", "--hybrid", "--wm-history", "3",
               "--wm-batch", "4", "--wm-every", "1", "--wm-warmup", "1"]
    for override in ("sim._target_=supermimic_research.runtime.flash_solver.WujiSimConfig",
                     "training.replay.capacity=64", "training.replay.minimum_size=4", "training.replay.batch_size=4"):
        command.extend(["--override", override])
    paths = os.pathsep.join((overlay, str(root / "src")))
    env = dict(os.environ, PYTHONPATH=paths, V2D_ASSETS_DIR=str(assets), OPENBLAS_NUM_THREADS="1")
    completed = subprocess.run(command, env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = read(output / "result.json")
    assert result["learner_steps"] == 24 and result["role"] == "per_reference_adaptation"
    assert result["native_sac_critic_updates"] == 9
    assert result["auxiliary"]["world_model_updates"] == 10
    assert result["auxiliary"]["imagined_actor_updates"] == 9
    assert result["auxiliary"]["aux_skipped"] == 0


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


@pytest.mark.skipif(sys.platform != "linux", reason="The frozen FlashSAC learner uses WSL")
def test_flashsac_checkpoint_update_matches_main_and_develop(inputs, tmp_path):
    root = Path(__file__).resolve().parents[1]
    legacy = Path(inputs["legacy_root"])
    script = root / "tools/check_sdk_learner_resume.py"
    receipts = []
    for index, source in enumerate((legacy / "src", root / "src")):
        output = tmp_path / f"update-{index}.json"
        env = dict(os.environ, PYTHONPATH=str(source), JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
        completed = subprocess.run(
            [inputs["flash_python"], "-B", str(script), inputs["flash_checkpoint_directory"],
             str(inputs["flash_checkpoint_steps"]), str(output), "--digest"],
            env=env, capture_output=True, text=True,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        receipts.append(read(output))
    assert receipts[0] == receipts[1]
    assert receipts[1]["update_after"] == receipts[1]["update_before"] + 1


@pytest.mark.skipif(sys.platform != "linux" or os.getenv("EGO2HAND_GPU_REGRESSION") != "1",
                    reason="The archived FlashSAC training job resumes on WSL CUDA")
def test_frozen_flashsac_training_job_resumes_after_migration(inputs, tmp_path):
    ledger = inputs.get("flash_resume_ledger")
    if ledger is None:
        pytest.skip("The archived training command is not configured")
    root = Path(__file__).resolve().parents[1]
    assets = Path(inputs["legacy_root"]) / "runs/multiskill_oakink_compact_v1/physical/assets"
    checkpoints = Path(inputs["flash_checkpoint_directory"])
    steps = inputs["flash_checkpoint_steps"]
    job = next(row for row in read(Path(ledger)) if (row["job"], row["status"]) == ("cold_train", "completed"))
    recorded = job["command"]
    worlds = int(recorded[recorded.index("--worlds-per-reference") + 1])
    output = tmp_path / "continued"
    command = [inputs["flash_python"], "-B", str(root / "tools/run_wuji_multiref_flashsac.py"), "train",
               "--out", str(output), "--steps", str(steps + worlds), "--checkpoint-every", str(worlds),
               "--evaluation-adaptation", "--resume-state", str(checkpoints / f"state_{steps}.safetensors"),
               "--resume-replay", str(checkpoints / f"replay_{steps}.safetensors")]
    for flag in ("--upstream", "--assets", "--worlds-per-reference", "--device", "--parquet",
                 "--curriculum-horizon-steps"):
        command.extend([flag, recorded[recorded.index(flag) + 1]])
    for index, flag in enumerate(recorded):
        if flag == "--override":
            command.extend([flag, recorded[index + 1]])
    env = dict(os.environ, PYTHONPATH=str(root / "src"), V2D_ASSETS_DIR=str(assets))
    completed = subprocess.run(command, env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    initial = read(output / "initial_learner.json")
    result = read(output / "result.json")
    assert initial["native_steps"] == steps
    assert result["learner_steps"] == steps + worlds
    assert result["per_reference_collected_steps_this_process"] == worlds
    assert result["native_sac_critic_updates"] > initial["critic_schedule"]


def test_sac_replay_uses_pre_reset_terminal_observation(inputs):
    require_rsl6()
    import torch

    from supermimic_research.tasks.ego_tracking.env import TrackingCfg, TrackingEnv
    from supermimic_research.tasks.ego_tracking.reference import load_reference
    from supermimic_research.tasks.ego_tracking.sac_runner import SacCfg, replay_state, sac_runner

    ref = load_reference(Path(inputs["ppo_reference"]))
    task = TrackingCfg(random_start_fraction=0.0)
    cfg = SacCfg(task=task, worlds=2, steps_per_world=4, iterations=1, warmup_transitions=4,
                 hidden_dims=(32, 32), batch_size=4, replay_capacity=16)
    env = TrackingEnv([ref], cfg.worlds, "cpu", cfg.task, seed=cfg.seed, training=True)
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
    cli("train-sac", "--reference", ref, "--config", recipe, "--device", "cpu", "--out", run)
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
        cli("train-sac", "--reference", inputs["ppo_reference"], "--config", config,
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
    assert receipt["environment_steps"] == 30
    if imagination:
        assert receipt["imagination"]["model_updates"] == 13
        assert receipt["imagination"]["actor_updates"] > 0


@pytest.mark.skipif(sys.platform != "linux", reason="Numerical comparison uses the frozen JAX environment")
def test_world_model_math_matches_frozen_flash_implementation(inputs, tmp_path):
    torch = pytest.importorskip("torch")
    from supermimic_research.learning.torch_imagination import ObservationDynamics

    torch.manual_seed(481)
    model = ObservationDynamics(3, 2, 8)
    obs, successor, act, reward = torch.randn(5, 3), torch.randn(5, 3), torch.randn(5, 2), torch.randn(5)
    term = torch.tensor([False, True, False, False, True])
    trunc = torch.tensor([False, False, False, True, False])
    model.calibrate(obs[None], successor[None], reward[None])
    snapshot = dict(obs=obs, successor=successor, action=act, reward=reward, term=term, trunc=trunc)
    snapshot.update({key: getattr(model, key) for key in (
        "state_center", "state_scale", "output_center", "output_scale",
    )})
    # Flax constructs the outer residual Dense before the inner Dense in the nested expression.
    for i, layer in enumerate((model.input, model.residual[3], model.residual[1], model.output, model.stop)):
        snapshot[f"Dense_{i}.kernel"] = layer.weight.T
        snapshot[f"Dense_{i}.bias"] = layer.bias
    snapshot["LayerNorm_0.scale"] = model.residual[0].weight
    snapshot["LayerNorm_0.bias"] = model.residual[0].bias
    packet = tmp_path / "weights.npz"
    np.savez(packet, **{k: v.detach().numpy() for k, v in snapshot.items()})
    from_jax = tmp_path / "jax.npz"
    script = """
import sys
import jax
import jax.numpy as jnp
import numpy as np
from supermimic_research.learning.flash_imagination import Dynamics, NativeSteps, Scales, predictions, training_loss

source = np.load(sys.argv[1])
params = {}
for name in source.files:
    if "." in name:
        layer, field = name.split(".")
        params.setdefault(layer, {})[field] = jnp.asarray(source[name])
scales = Scales(*(jnp.asarray(source[k]) for k in ("state_center", "state_scale", "output_center", "output_scale")))
model = Dynamics(4, width=8)
obs, action, successor = (jnp.asarray(source[k]) for k in ("obs", "action", "successor"))
context = jnp.empty((len(obs), 0), dtype=jnp.float32)
batch = NativeSteps(obs, context, action, successor, context, source["reward"][:, None], source["term"], source["trunc"])
state, reward, stop = predictions(model, params, scales, obs, action)
loss, _ = training_loss(model, params, scales, batch)
gradient = jax.grad(lambda a: sum(v.sum() for v in predictions(model, params, scales, obs, a)))(action)
np.savez(sys.argv[2], state=state, reward=reward[:, 0], stop=stop, loss=loss, gradient=gradient)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(inputs["legacy_root"]) / "src"),
               JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run([inputs["flash_python"], "-B", "-c", script, str(packet), str(from_jax)],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    action = act.requires_grad_()
    state, predicted_reward, stop = model(obs, action)
    gradient, = torch.autograd.grad(state.sum() + predicted_reward.sum() + stop.sum(), action)
    loss = model.sequence_loss(obs[None], act[None], successor[None], reward[None], term[None], (term | trunc)[None])
    with np.load(from_jax) as expected:
        for name, value in (("state", state), ("reward", predicted_reward), ("stop", stop),
                            ("loss", loss), ("gradient", gradient)):
            np.testing.assert_allclose(value.detach().numpy(), expected[name], rtol=3e-6, atol=1e-6, err_msg=name)


@pytest.mark.skipif(sys.platform != "linux", reason="Frozen phase-2 receipts record WSL paths")
def test_phase2_frozen_model_exports_and_endpoint_audit_match(inputs, tmp_path):
    root = Path(__file__).resolve().parents[1]
    artifacts = Path(inputs["legacy_root"])
    study = artifacts / "runs/phase2_final_comparison_v1"
    checkpoints = sorted((artifacts / "runs/phase2_local_fit_contact6_v1").glob("priv0_w512_seed*.pt"))
    assert len(checkpoints) == 3
    branch_rollouts = artifacts / "runs/phase2_branches_fresh_offline_contact6_v1"
    summaries, model_outputs = [], []
    for index, code in enumerate((artifacts, root)):
        env = dict(os.environ, PYTHONPATH=str(code / "src"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
        summary = tmp_path / f"summary-{index}.json"
        model_output = tmp_path / f"models-{index}"
        invocations = (
            ["summarize_phase2_final.py", study, summary,
             *(["--artifact-root", artifacts] if index else [])],
            ["phase2_rollout_model.py", model_output, branch_rollouts, *checkpoints],
        )
        for tool, *args in invocations:
            proc = subprocess.run([sys.executable, "-B", str(code / "tools" / tool), *map(str, args)],
                                  env=env, capture_output=True, text=True)
            assert proc.returncode == 0, proc.stdout + proc.stderr
        summaries.append(read(summary))
        model_outputs.append(model_output)
    assert summaries[0] == summaries[1]
    for checkpoint in checkpoints:
        with np.load(model_outputs[0] / f"{checkpoint.stem}.npz") as a, np.load(
            model_outputs[1] / f"{checkpoint.stem}.npz"
        ) as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{checkpoint.stem}/{key}")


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

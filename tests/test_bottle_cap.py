import json
from math import tau
from pathlib import Path

import mujoco
import numpy as np
import pytest

from ego2hand_rl.assets.robots import wuji_hand2


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixture_hand(tmp_path):
    """Minimal named drives for exercising the manager and the physical thread."""
    links, drives = [], []
    for i, name in enumerate(wuji_hand2.FINGER_JOINTS):
        links.append(
            f'<body name="{name}_link" pos="{0.2 + i * 0.02} 0 0">'
            f'<joint name="{name}" range="-1.5 1.5"/>'
            '<geom type="sphere" size=".004" mass=".005"/>'
            '</body>'
        )
        drives.append(f'<position joint="{name}" kp="2" kv=".1" ctrlrange="-1.5 1.5"/>')
    robot = tmp_path / "right.xml"
    robot.write_text(
        '<mujoco><compiler angle="radian"/><worldbody><body name="r_mount">'
        '<geom type="sphere" size=".01" mass=".06"/><body name="r_wrist">'
        f'{"".join(links)}</body></body></worldbody><actuator>{"".join(drives)}</actuator></mujoco>',
        encoding="utf-8",
    )
    return robot


def test_thread_proxy_enforces_screw_pitch():
    from ego2hand_rl.assets.objects.bottle import BottleObject

    center = (0, 0, 0.25)
    bottle = BottleObject()
    spec = mujoco.MjSpec()
    bottle.attach(spec, center)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = 0.002
    model = spec.compile()
    data = mujoco.MjData(model)
    hinge = model.joint("thread_turn")
    slide = model.joint("thread_slide")
    cap = model.joint("cap_free")
    data.qfrc_applied[int(hinge.dofadr[0])] = .002
    for _ in range(160):
        mujoco.mj_step(model, data)
    turns = data.qpos[int(hinge.qposadr[0])] / tau
    height = data.qpos[int(slide.qposadr[0])]
    assert not data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
    assert turns > 0.1
    assert height == pytest.approx(turns * bottle.pitch_m, abs=0.0004)
    assert data.qpos[int(cap.qposadr[0]) + 2] == pytest.approx(center[2] + height, abs=0.0004)


def test_release_hold_partial_reset_and_resistance_progress(fixture_hand, monkeypatch):
    pytest.importorskip("mjlab")
    import torch

    from ego2hand_rl.envs.backends import BackendCfg
    from ego2hand_rl.tasks import get_task

    task = get_task("in_hand.bottle_cap")
    scene = task.load_scene(ROOT / "configs/in_hand/wuji_hand2_bottle.toml", fixture_hand)
    cfg = task.config_type(
        horizon=6, hold_steps=2, release_turns=0.25, cap_scale_range=(0.9, 1.1), bottle_xy_range_m=(0.008, 0.007),
        resistance_profile=[dict(from_turns=0.0, torque_nm=0.004), dict(from_turns=0.20, torque_nm=0.008)],
        resistance_curriculum=[dict(from_environment_steps=0, multiplier=0.5),
                               dict(from_environment_steps=64, multiplier=2.0)],
    )
    env = task.make_env(scene, 2, "cpu", cfg, backend=BackendCfg(), seed=3, training=True)
    b = env.runtime
    try:
        original_other_xy = b.offset_xy[1].clone()
        original_other_scale = b.cap_scale[1].clone()
        # Rotation without enough axial travel must keep the cap engaged.
        b.data.qpos[0, b.turn] = tau * 0.3
        b.update_status()
        assert b.data.eq_active[:, b.clutch].tolist() == [True, True]
        np.testing.assert_allclose(b.resistance().numpy(), [0.004, 0.002])
        env.restore_progress({"resistance_environment_steps": 64})
        np.testing.assert_allclose(b.resistance().numpy(), [0.016, 0.008])

        b.data.qpos[0, b.slide] = scene.bottle.pitch_m * 0.3
        b.update_status()
        assert b.released.tolist() == [True, False]
        assert b.data.eq_active[:, b.clutch].tolist() == [False, True]

        # Lift alone and a single-sided contact must not satisfy the hold.
        b.data.qpos[0, b.cap.start + 2] = scene.cap_center[2] + cfg.lift_m + 0.005
        def force():
            loads = torch.zeros((2, 6))
            loads[0, 0] = 0.3
            return loads

        empty = lambda: torch.zeros((2, 6))
        monkeypatch.setattr(b.contacts_thumb, "measure", force)
        monkeypatch.setattr(b.contacts_fingers, "measure", empty)
        b.update_status()
        assert not b.success.any()
        monkeypatch.setattr(b.contacts_fingers, "measure", force)
        b.update_status()
        assert not b.success.any()
        b.update_status()
        assert b.success.tolist() == [True, False]

        env.env.reset(env_ids=torch.tensor([0]))
        assert b.data.eq_active[:, b.clutch].tolist() == [True, True]
        assert not b.released.any() and not b.success.any()
        torch.testing.assert_close(b.offset_xy[1], original_other_xy)
        torch.testing.assert_close(b.cap_scale[1], original_other_scale)
        assert env.progress_state() == {"resistance_environment_steps": 64}
    finally:
        env.close()


def test_bottle_benchmark_records_five_reproducible_conditions(fixture_hand, tmp_path):
    pytest.importorskip("mjlab")
    from ego2hand_rl.cli import main

    out = tmp_path / "benchmark"
    config = tmp_path / "test.toml"
    config.write_text(
        f'[experiment]\ntask = "in_hand.bottle_cap"\n[task]\nhorizon = 2\nhold_steps = 2\n',
        encoding="utf-8",
    )
    assert main(["infer", "--zero", "--config", str(config), "--scene", str(ROOT / "configs/in_hand/wuji_hand2_bottle.toml"),
                 "--robot-model", str(fixture_hand), "--device", "cpu", "--benchmark", "--out", str(out)]) == 0
    results = json.loads((out / "benchmark.json").read_bytes())["conditions"]
    assert set(results) == {"configured", "nominal", "cap_size", "bottle_xy", "combined"}

    def first(case):
        return json.loads((out / case / "evaluation.json").read_bytes())["episodes"][0]

    case = first("combined")
    assert case["cap_scale"] == first("cap_size")["cap_scale"] != 1.0
    assert case["bottle_xy_m"] == first("bottle_xy")["bottle_xy_m"] != [0.0, 0.0]
    assert first("nominal")["elapsed_sim_s"] == pytest.approx(0.04)

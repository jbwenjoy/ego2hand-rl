"""Save and render MuJoCo episode states without advancing physics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from ego2hand_rl.assets.scenes.mujoco import load_scene
from ego2hand_rl.utils.artifacts import member_pin, verify_file_pin
from ego2hand_rl.utils.json import write_json


class SceneRecorder:
    def __init__(self, model, output, dt, backend):
        self.output = output
        self.dt = dt
        self.data = backend.data
        self.frames = []
        mujoco.mj_saveModel(model, str(output / "scene.mjb"), None)
        write_json(output / "recording.json", dict(
            schema="ego2hand.recording.v1", scene=member_pin(output / "scene.mjb"), control_dt_s=dt,
        ))

    def capture(self):
        self.frames.append((self.data.qpos.copy(), self.data.qvel.copy()))

    def save(self, episode):
        path = self.output / f"episode-{episode:04d}.npz"
        qpos, qvel = map(np.stack, zip(*self.frames))
        np.savez_compressed(path, qpos=qpos, qvel=qvel, time_s=np.arange(len(qpos)) * self.dt)
        self.frames.clear()
        return {"name": path.name, **member_pin(path)}


def _recorded_states(folder, episode, reference_path):
    if reference_path is None:
        recording = json.loads((folder / "recording.json").read_bytes())
        if recording.get("schema") != "ego2hand.recording.v1":
            raise ValueError("Unknown recording schema")
        evaluation = json.loads((folder / "evaluation.json").read_bytes())
        entry = evaluation["episodes"][episode]["recording"]
        path = verify_file_pin({**entry, "path": folder / f"episode-{episode:04d}.npz"})
        scene = verify_file_pin({**recording["scene"], "path": folder / "scene.mjb"})
        with np.load(path, allow_pickle=False) as dataset:
            return load_scene(scene), dataset["qpos"], dataset["time_s"]

    from ego2hand_rl.data.reference import load_reference

    reference = load_reference(reference_path)
    receipt = json.loads((folder / "rollout.json").read_bytes())
    if episode != 0 or receipt["reference"] != reference.identity:
        raise ValueError("Expected episode zero and the reference used for this rollout")
    controls = verify_file_pin({**receipt["controls"], "path": folder / "controls.npz"})
    with np.load(controls, allow_pickle=False) as dataset:
        qpos = dataset["qpos"]
    return load_scene(reference.model_path), qpos, reference.time_s[:len(qpos)]


def render_rollout(folder: Path, output: Path, *, reference_path=None, episode=0, width=640, height=480, fps=None):
    import imageio.v2 as imageio

    if min(width, height) < 16 or width % 2 or height % 2 or episode < 0 or (fps is not None and fps < 1):
        raise ValueError("Rendering requires even dimensions >= 16, a nonnegative episode and positive FPS")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 output")
    if output.exists():
        raise FileExistsError(output)
    model, positions, time = _recorded_states(folder, episode, reference_path)
    if len(time) < 2 or positions.shape != (len(time), model.nq) or not np.isfinite(positions).all():
        raise ValueError("Expected a nonempty recorded trajectory with a control clock")
    fps = fps or max(1, round(1 / (time[1] - time[0])))
    frames = np.searchsorted(time, np.arange(round(time[-1] * fps) + 1) / fps, side="right") - 1
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=output.parent) as temporary:
        staged = Path(temporary) / "rollout.mp4"
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            with imageio.get_writer(staged, fps=fps, macro_block_size=2) as video:
                for i in frames:
                    data.qpos[:] = positions[i]
                    mujoco.mj_kinematics(model, data)
                    renderer.update_scene(data, camera=camera)
                    video.append_data(renderer.render())
        staged.rename(output)
    return dict(schema="ego2hand.render.v1", episode=episode, frames=len(frames), fps=fps, video=member_pin(output))

"""Run RSL-RL outside the frozen simulator environment on matched rollouts."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter

import numpy as np
from rsl_rl.env import VecEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from tensordict import TensorDict
import torch


END = 162
ROLLOUT_STEPS = 27
SCALES = [.93,.94,.95,.96,.97,.985,1.,1.,1.,1.015,1.03,1.04,1.05,1.06,1.07,1.08]


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


@contextmanager
def worker(a):
    parent, child = socket.socketpair()
    path = Path(__file__).with_name("whiteboard_dr_worker.py")
    env = dict(os.environ, PYTHONPATH=a.sim_path, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cpu")
    task = [str(a.sim_python), "-Bu", str(path), str(a.legacy), str(a.physical),
            "--worlds", str(a.worlds), "--start-frame", str(a.start_frame), "--fd", str(child.fileno())]
    with (a.out/"worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(task, env=env, pass_fds=(child.fileno(),), stdout=log, stderr=subprocess.STDOUT)
        child.close()
        with Connection(parent.detach()) as channel:
            try:
                yield channel
                channel.send(("close", None))
            finally:
                if process.poll() is None:
                    try:
                        process.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        process.wait(timeout=8)
    if process.returncode:
        raise RuntimeError(f"Simulator exited with status {process.returncode}")


def receive(channel):
    ok, payload = channel.recv()
    if not ok:
        raise RuntimeError(payload)
    return payload


class RemoteWindow(VecEnv):
    num_actions = 3
    device = "cpu"
    def __init__(self, channel, n, start):
        self.channel = channel
        self.num_envs = n
        self.max_episode_length = END - start
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.metadata = receive(channel)
        self.cfg = self.metadata.pop("config")
        self.observe(self.metadata.pop("observation"))

    def call(self, op, payload=None):
        self.channel.send((op, payload))
        return receive(self.channel)

    def observe(self, values):
        x = torch.from_numpy(values)
        self.observation = TensorDict({"policy": x}, batch_size=[self.num_envs])

    def get_observations(self):
        return self.observation

    def step(self, actions):
        out = self.call("transition", (actions.detach().cpu().numpy(), True))
        self.observe(out["obs"])
        mask = torch.from_numpy(out["done"])
        self.episode_length_buf += 1
        self.episode_length_buf[mask] = 0
        return self.observation, torch.from_numpy(out["reward"]), mask, {}

    def evaluate(self, scales, actor=None):
        self.observe(self.call("eval", list(scales)))
        for _ in range(self.max_episode_length):
            action = np.zeros((self.num_envs, 3), np.float32)
            if actor is not None:
                with torch.inference_mode():
                    action = actor(self.observation).cpu().numpy()
            out = self.call("transition", (action, False))
            self.observe(out["obs"])
        return self.call("score")


def actor_digest(actor):
    sha = hashlib.sha256()
    for name, param in actor.state_dict().items():
        sha.update(name.encode())
        sha.update(np.ascontiguousarray(param.detach().numpy()).tobytes())
    return sha.hexdigest()


def main(a):
    a.legacy = a.legacy.resolve(strict=True)
    a.out = a.out.resolve()
    if a.out.is_relative_to(a.legacy):
        raise ValueError("Use a separate results directory outside the legacy checkout")
    if a.iterations <= 0 or a.worlds <= 0:
        raise ValueError("Specify positive world and iteration counts")
    a.out.mkdir(parents=True, exist_ok=False)
    stages = json.loads(a.physical.read_bytes())
    if not stages["repeats"] or not all(
        row["end"] >= END and row["self_pen_mm"] <= .5 and row["object_pen_mm"] <= 2.
        and all(stroke["directional_progress"] > 0 for stroke in row["details"])
        and sum(stroke["loaded"] for stroke in row["details"]) >= 15
        for row in stages["repeats"]
    ):
        raise ValueError("The supplied nominal repeats have not passed the first-return physical gates")
    torch.set_num_threads(1)
    task_cfg = RslRlOnPolicyRunnerCfg(
        num_steps_per_env=ROLLOUT_STEPS, max_iterations=a.iterations,
        obs_groups={"actor": ("policy",), "critic": ("policy",)},
        logger="tensorboard", upload_model=False, save_interval=a.iterations,
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=.0003),
    )
    task_cfg.actor.hidden_dims = task_cfg.critic.hidden_dims = (64, 64)
    spec = asdict(task_cfg)
    spec["actor"]["distribution_cfg"]["init_std"] = .45
    scales = SCALES if a.worlds == len(SCALES) else np.linspace(.93,1.07,a.worlds).tolist()
    nominal = [1.]*a.worlds
    started = perf_counter()
    with worker(a) as channel:
        env = RemoteWindow(channel, a.worlds, a.start_frame)
        pretest = dict(initial=env.metadata, nominal=env.evaluate(nominal), heldout=env.evaluate(scales))
        write(a.out/"baseline.json", pretest)
        print("Zero residual", sum(x["passed"] for x in pretest["nominal"]),
              sum(x["passed"] for x in pretest["heldout"]), flush=True)
        rows = []
        for seed in a.seeds:
            expected_actor = None
            for arm, scale_range in (("nominal",0.),("dr",.06)):
                folder = a.out/f"seed-{seed}-{arm}"
                folder.mkdir()
                env.observe(env.call("train",(seed, scale_range)))
                env.episode_length_buf.zero_()
                torch.manual_seed(seed)
                settings = deepcopy(spec)
                settings["seed"] = seed
                solver = MjlabOnPolicyRunner(env, settings, log_dir=None, device="cpu")
                initial = actor_digest(solver.alg.get_policy())
                if expected_actor is None:
                    expected_actor = initial
                elif expected_actor != initial:
                    raise RuntimeError("Paired actor initialization differs")
                step_start = perf_counter()
                solver.learn(a.iterations)
                elapsed = perf_counter()-step_start
                stats = env.call("stats")
                assert stats["steps"] == a.worlds * a.iterations * ROLLOUT_STEPS
                torch.save(solver.alg.save(), folder/"model.pt")
                actor = solver.get_inference_policy("cpu")
                fixed = env.evaluate(nominal, actor) if a.start_frame else None
                heldout = env.evaluate(scales, actor)
                if fixed is None:
                    fixed = [row for row in heldout if row["scale"] == 1.]
                report = dict(seed=seed, arm=arm, updates=a.iterations, seconds=elapsed,
                              initial_actor_sha256=initial, trained_actor_sha256=actor_digest(actor), **stats,
                              nominal=fixed, heldout=heldout)
                write(folder/"result.json", report)
                rows.append(report)
                print(seed,arm,stats["steps"],sum(x["passed"] for x in report["heldout"]),flush=True)
                write(a.out/"result.json", dict(
                    reference_clock_hz=30,train_window=[a.start_frame,END],same_initial_state_sha256=env.metadata["initial_sha256"],
                    learner={k:version(k) for k in ("torch","rsl-rl-lib")}, cases=rows, heldout_scales=scales,
                    baseline_sha256=hashlib.sha256(a.physical.read_bytes()).hexdigest(),
                    experiment_seconds=perf_counter()-started))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--legacy",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--sim-python",type=Path,required=True)
    p.add_argument("--sim-path",required=True)
    p.add_argument("--worlds",type=int,default=16)
    p.add_argument("--start-frame", type=int, choices=(0, 135), default=135)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,73,124])
    p.add_argument("--iterations",type=int,default=12)
    main(p.parse_args())

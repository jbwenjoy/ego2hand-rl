"""Own the validated Newton/Warp worlds in the frozen FlashCHORD process."""
import argparse
import hashlib
import json
from multiprocessing.connection import Connection
from pathlib import Path
import traceback

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from replay_wipe_timestep import _work_reference, corrected_inputs, rebuilt, source_truth
from supermimic_research.runtime.flash_newton15 import legacy_dof_targets
from supermimic_research.runtime.whiteboard_batch import FeedbackBatch, WhiteboardWarpBatch
from supermimic_research.ego.contact_relations import tangent_path_metrics


END = 162
WORK_START, RETURN_START = 144, 155
MAX_ACTION = np.array([.008, .008, .003], dtype=np.float32)


class WindowEnv:
    def __init__(self, batch, policy, start):
        self.batch = batch
        self.num_envs = n = batch.worlds
        self.start = start
        self.max_episode_length = END - start
        self.cfg = {"source_intervals": [start, END], "wrist_residual_m": MAX_ACTION.tolist()}
        self.base = FeedbackBatch(batch, policy, 35)
        self.frames = np.zeros(n, np.int32)
        self.scales = np.ones(n, np.float32)
        self.rng = np.random.default_rng()
        self.random_range = 0.
        self.total_steps = 0
        self.sampled = []
        self.hand = self.face = self.board = np.zeros(n)
        for frame in range(start):
            target = self.base.target(frame, self.face, self.board)
            _, done = batch.step(frame, target)
            self.face, self.hand, self.board = batch.measure()
            if done.any():
                raise RuntimeError(f"Nominal prefix terminated at {frame+1} in worlds {np.flatnonzero(done).tolist()}")
        self.initial = batch.snapshot()
        self.initial_load = tuple(np.copy(x) for x in (self.face, self.hand, self.board))
        _, object_pose = batch.observe()
        self.local = self.workpoints(object_pose)
        self.initial_local = self.local.copy()
        self.displacement = np.zeros((n, 3))
        self.frames.fill(start)

    def workpoints(self, pose):
        points = pose[:, :3] + Rotation.from_quat(pose[:, 3:]).apply(self.batch.point)
        return (points - self.batch.origin) @ self.batch.basis

    def reset_worlds(self, mask, scales=None):
        self.batch.restore(self.initial, mask)
        self.base.reset(mask)
        self.frames[mask] = self.start
        if scales is None:
            scales = self.rng.uniform(1-self.random_range, 1+self.random_range, int(mask.sum()))
            self.sampled.extend(scales.tolist())
        self.scales[mask] = scales
        self.batch.friction(self.scales)
        for load, saved in zip((self.face, self.hand, self.board), self.initial_load):
            load[mask] = saved[mask]
        self.local[mask] = self.initial_local[mask]
        self.displacement[mask] = 0

    def get_observations(self):
        b = self.batch
        f = np.minimum(self.frames, END - 1)
        palm, obj = b.observe()
        immediate = b.xy[f+1] - self.local[:, :2]
        velocity = b.xy[f+1] - b.xy[f]
        twist = (Rotation.from_quat(obj[:, 3:]).inv() * b.r[f]).as_rotvec()
        geometry = Rotation.from_quat(palm[:, 3:]).inv().apply(obj[:, :3] - palm[:, :3])
        values = np.column_stack((
            immediate/.05, self.local[:, 2]/.02, velocity/.015, self.displacement/.015,
            self.face/3., self.hand/8., self.board/4., twist, geometry/.10,
            (self.frames-self.start)/self.max_episode_length,
        ))
        return np.clip(values, -8., 8.).astype(np.float32)

    def transition(self, actions):
        b = self.batch
        frame = self.frames.copy()
        action = np.clip(actions, -1., 1.)
        target = self.base.target(frame, self.face, self.board)
        if target is None:
            target = b.base[frame].copy()
            b.rotation_weight.zero_()
        target[:, b.wp] += (action * MAX_ACTION) @ b.basis.T
        pose, failed = b.step(frame, target)
        self.face, self.hand, self.board = b.measure()
        points = self.workpoints(pose)
        self.displacement = points - self.local
        self.local = points
        self.frames += 1
        pen = b.pen_buffer.numpy() * 1000.
        eligible = frame >= WORK_START
        loaded = (self.face >= .10) & (self.hand >= .10)
        ref_delta = b.xy[frame+1] - b.xy[frame]
        correct = np.sum(self.displacement[:, :2] * ref_delta, axis=1) / np.maximum(
            np.linalg.norm(ref_delta, axis=1), .001)
        error = np.linalg.norm(points[:, :2]-b.xy[frame+1], axis=1)
        rewards = (-.18*error/.05 + eligible*(.5*loaded + .7*np.clip(correct/.012, -2, 2))
                   -.24*np.maximum(pen[:,0]-2.,0.) -.45*np.maximum(pen[:,1]-.5,0.)
                   -.035*np.mean(action**2, axis=1) - 2.0*failed)
        done = failed | (self.frames >= END)
        return rewards, done, failed, loaded, pen

def evaluate_window(b, scales, xy, all_loaded, all_pen, last, start):
    xy, all_loaded, all_pen = np.asarray(xy), np.asarray(all_loaded), np.asarray(all_pen)
    rows = []
    for world, stop in enumerate(last):
        trace = xy[:, world]
        valid_end = int(stop) - start
        result = dict(scale=float(scales[world]), stop=int(stop),
                      loaded=int(all_loaded[WORK_START-start:valid_end, world].sum()),
                      completed_slip_window=bool(stop >= 119) if start < 119 else None,
                      object_pen_mm=float(all_pen[:valid_end, world, 0].max()),
                      self_pen_mm=float(all_pen[:valid_end, world, 1].max()))
        for key, lo, hi in (("forward", WORK_START, RETURN_START), ("return", RETURN_START, END)):
            hi = min(int(stop), hi)
            result[key] = (tangent_path_metrics(b.xy[lo:hi+1], trace[lo-start:hi-start+1], np.ones(hi-lo,bool))
                           ["directional_progress"] if hi>lo else None)
        result["passed"] = bool(stop==END and result["loaded"]>=15 and
                                result["forward"] is not None and result["forward"]>0 and
                                result["return"] is not None and result["return"]>0 and
                                result["object_pen_mm"]<=2 and result["self_pen_mm"]<=.5)
        rows.append(result)
    return rows



def serve(path, config, worlds, start, conn):
    wp.set_device("cuda:0")
    with legacy_dof_targets():
        paths, actor, reference = corrected_inputs(path)
        truth, _, _ = source_truth(reference)
        work_reference = _work_reference(reference, truth)
        with np.load(paths["commands"], allow_pickle=False) as saved:
            tape = dict(saved)
        scene = rebuilt(reference, actor, True, contact_cone="elliptic", contact_capacity=4096, world_count=worlds)
        batch = WhiteboardWarpBatch(scene, tape, truth, work_reference, config["hand_tau"])
        task = WindowEnv(batch, config, start)
        mask = np.ones(worlds, bool)
        h = hashlib.sha256()
        for name, arr in task.initial.items():
            h.update(name.encode())
            h.update(np.ascontiguousarray(arr).tobytes())
        conn.send((True, dict(observation=task.get_observations(), initial_sha256=h.hexdigest(),
                             config=task.cfg, base_friction=batch.base_friction[0,:,0].tolist())))
        log = None
        while True:
            kind, params = conn.recv()
            if kind == "close":
                break
            if kind == "train":
                seed, random_range = params
                task.rng = np.random.default_rng(seed+283)
                task.random_range = random_range
                task.total_steps = 0
                task.sampled.clear()
                task.reset_worlds(mask)
                response = task.get_observations()
            elif kind == "eval":
                scales = params
                task.reset_worlds(mask, scales)
                log = dict(scales=scales, xy=[task.local[:, :2].copy()], loaded=[], pen=[], last=np.full(worlds, END))
                response = task.get_observations()
            elif kind == "transition":
                actions, training = params
                if not training:
                    actions = np.where((task.frames < log["last"])[:, None], actions, 0.)
                reward, done, failed, loaded, pen = task.transition(actions)
                if training:
                    task.total_steps += worlds
                    if done.any():
                        task.reset_worlds(done)
                else:
                    log["xy"].append(task.local[:, :2].copy())
                    log["loaded"].append(loaded.copy())
                    log["pen"].append(pen.copy())
                    log["last"] = np.minimum(log["last"], np.where(failed, task.frames, END))
                response = dict(obs=task.get_observations(), reward=reward.astype(np.float32), done=done)
            elif kind == "score":
                response = evaluate_window(batch, log["scales"], log["xy"], log["loaded"], log["pen"], log["last"], start)
            elif kind == "stats":
                response = dict(steps=task.total_steps, train_friction_min=min(task.sampled),
                                train_friction_max=max(task.sampled), train_domains_sampled=len(task.sampled))
            else:
                raise ValueError(f"Unknown command {kind}")
            conn.send((True, response))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("legacy", type=Path)
    p.add_argument("physical", type=Path)
    p.add_argument("--worlds", type=int, required=True)
    p.add_argument("--start-frame", type=int, choices=(0, 135), required=True)
    p.add_argument("--fd", type=int, required=True)
    args = p.parse_args()
    data = json.loads(args.physical.read_bytes())
    with Connection(args.fd) as connection:
        try:
            serve(args.legacy, data["config"], args.worlds, args.start_frame, connection)
        except (EOFError, BrokenPipeError):
            pass
        except Exception:
            connection.send((False, traceback.format_exc()))
            raise

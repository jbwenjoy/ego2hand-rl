"""Capture the per-digit grasp and solver state around a whiteboard contact event."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.runtime.flash_quality import FaceRecorder
from supermimic_research.strict_json import write_json


class WhiteboardContactRecorder(FaceRecorder):
    def __init__(self, env, point, radius, *, window, output: Path):
        super().__init__(env, point, radius)
        self.window = window
        self.output = output
        self.substeps = env.config.sim.substeps
        self.start, self.stop = (i * self.substeps for i in window)
        self.palm_id = self.hand.palm_frame.body_id
        self.body_ids = [self.palm_id, self.obj_id]
        self.body_weight = float(env.model.body_mass.numpy()[self.obj_id]) * 9.81
        self.digits = np.zeros(env.model.shape_count, dtype=np.int32)
        for link in self.hand.link_geometry:
            for digit in range(1, 6):
                if f"finger{digit}_" in link.link_name:
                    self.digits[list(link.shape_ids)] = digit
        self.poses = []
        self.contact_positions = []
        self.actual_efforts = []

    def step(self, s0, s1, control, contacts, dt):
        tick = len(self.samples)
        super().step(s0, s1, control, contacts, dt)
        if self.start <= tick < self.stop:
            data = self.solver.mjw_data
            n = int(contacts.rigid_contact_count.numpy()[0])
            a = contacts.rigid_contact_shape0.numpy()[:n]
            b = contacts.rigid_contact_shape1.numpy()[:n]
            obj_a, obj_b = np.isin(a, self.object_ids), np.isin(b, self.object_ids)
            hand_a, hand_b = np.isin(a, self.hand_ids), np.isin(b, self.hand_ids)
            support_a, support_b = np.isin(a, self.support_ids), np.isin(b, self.support_ids)
            relevant = ((obj_a & (hand_b | support_b)) | (obj_b & (hand_a | support_a)) | (hand_a & hand_b))
            world_points = data.contact.pos.numpy()[:n][relevant]
            if len(world_points) != self.contact_offsets[-1] - self.contact_offsets[-2]:
                raise ValueError("Solver contact points and recorded rows differ")
            self.contact_positions.append(world_points)
            self.poses.append(s1.body_q.numpy()[self.body_ids])
            self.actual_efforts.append(data.qfrc_actuator.numpy()[0])

    def materialize(self):
        trace = super().materialize()
        if len(self.samples) < self.stop:
            raise ValueError("Requested contact window extends beyond the replayed commands")
        lo, hi = trace["contact_offsets"][[self.start, self.stop]]
        offsets = trace["contact_offsets"][self.start:self.stop + 1] - lo
        rows = trace["contact_rows"][lo:hi]
        poses = np.stack(self.poses)
        np.savez_compressed(
            self.output / "contact-window.npz", offsets=offsets, contacts=rows, poses=poses,
            contact_fields=trace["contact_fields"], shape_labels=np.array(self.env.model.shape_label),
            world_points=np.concatenate(self.contact_positions), actuator_effort=np.stack(self.actual_efforts),
            object_ids=self.object_ids, hand_ids=self.hand_ids, support_ids=self.support_ids,
            digits=self.digits, body_weight_N=self.body_weight, intervals=self.window, substeps=self.substeps,
            wrist_and_finger_targets=trace["command_joint_target_pos"][self.start:self.stop],
            applied_effort=trace["command_joint_f"][self.start:self.stop],
        )
        write_json(self.output / "contact-window.json", self._summarize(rows, offsets, poses))
        return trace

    def _summarize(self, rows, offsets, poses):
        a, b = rows[:, :2].astype(int).T
        obj_a, obj_b = np.isin(a, self.object_ids), np.isin(b, self.object_ids)
        other = np.where(obj_a, b, a)
        hand = (obj_a | obj_b) & np.isin(other, self.hand_ids)
        frame = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)) // self.substeps
        count = self.window[1] - self.window[0]
        load = np.zeros((count, 6))
        np.add.at(load, (frame[hand], self.digits[other[hand]]), rows[hand, 9])
        load /= self.substeps * self.body_weight
        vertical = np.bincount(frame[hand], rows[hand, 8] * np.where(obj_a[hand], 1., -1.), minlength=count)
        vertical /= self.substeps * self.body_weight
        endpoints = poses[self.substeps - 1::self.substeps]
        palm, obj = endpoints[:, 0], endpoints[:, 1]
        wrist = Rotation.from_quat(palm[:, 3:])
        relative = wrist.inv() * Rotation.from_quat(obj[:, 3:])
        offset = wrist.inv().apply(obj[:, :3] - palm[:, :3])
        supports = self.body_weight * self.substeps
        support = np.asarray(self.samples)[self.start:self.stop, 1].reshape(count, self.substeps).sum(1) / supports
        face = np.asarray(self.work_load)[self.start:self.stop].reshape(count, self.substeps).sum(1) / supports
        return dict(
            intervals=self.window, substeps=self.substeps, body_weight_N=self.body_weight,
            palm_thumb_to_little_normal_load_bw=load.tolist(), support_normal_load_bw=support.tolist(),
            hand_upward_force_bw=vertical.tolist(), work_face_normal_load_bw=face.tolist(),
            object_in_palm_translation_m=offset.tolist(),
            object_in_palm_quaternion_xyzw=relative.as_quat().tolist(),
        )

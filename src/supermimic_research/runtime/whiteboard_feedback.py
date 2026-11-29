"""State feedback for the first wiping stroke and return of a frozen demonstration."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.runtime.compiled_support_geometry import object_support_parts


def _bound(vector, maximum):
    norm = float(np.linalg.norm(vector))
    return vector * min(1., maximum / max(1e-12, norm))


@dataclass(frozen=True)
class WhiteboardFeedbackCfg:
    onset: int
    press_start: int
    normal_measure: str
    force_integral_gain: float
    target_load: float
    return_load: float
    plane_bias: float
    work_normal: float
    work_clearance: float
    work_tangent: float
    direct_tangent: float
    lead: int
    turn_lead: int
    turn_gain: float
    work_slew: float
    face_align: float
    effort_blend: float
    rock: float
    turn_time: int
    direct_normal: float
    force_p: float

    def __post_init__(self):
        if not all(np.isfinite(value) for name, value in vars(self).items() if name != "normal_measure"):
            raise ValueError("Feedback settings must be finite")
        if not 0 < self.onset <= self.press_start <= self.turn_time or min(self.lead, self.turn_lead) < 1:
            raise ValueError("Expected ordered source intervals and positive preview lengths")
        if self.normal_measure not in ("work_face", "whole_support"):
            raise ValueError("Choose which actual normal load to regulate")
        if not 0 <= self.effort_blend <= 1 or min(self.target_load, self.return_load, self.work_slew) <= 0:
            raise ValueError("Require bounded wrist effort blending and positive force and slew targets")


class WhiteboardFeedback:
    """Correct wrist targets against the measured work point, force and orientation."""

    def __init__(self, env, cfg, tape, *, origin, basis, site, xy):
        self.env, self.cfg, self.tape = env, cfg, tape
        self.origin, self.basis, self.site, self.xy = origin, basis, site, xy
        self.substeps = env.config.sim.substeps
        if self.substeps != 40 or cfg.turn_time >= len(tape["body_q"]) - 1:
            raise ValueError("The feedback configuration must fit the 30 Hz recorded command prefix")
        hand = env.scene.layout.hand("right")
        self.position_ids = list(hand.wrist_pos_dof_ids)
        self.rotation_ids = list(hand.wrist_orient_dof_ids)
        self.palm_id = hand.palm_frame.body_id
        self.object_id = env.scene.objects[0].bodies[0].body_id
        self.body_weight = float(env.model.body_mass.numpy()[self.object_id]) * 9.81
        self.cloud = np.concatenate(object_support_parts(env))
        self.target = None
        self.translation = np.zeros(3)
        self.rotation = np.zeros(3)
        self.pressure = 0.

    def prepare(self, frame, recorder):
        cfg = self.cfg
        if frame < cfg.onset:
            return
        nominal = self.tape["command_joint_target_pos"][frame * self.substeps].copy()
        correction = np.zeros(3)
        turn = np.zeros(3)
        if frame >= cfg.press_start:
            plane, normal = self.basis[:, :2], self.basis[:, 2]
            palm, obj = self.env.state_0.body_q.numpy()[[self.palm_id, self.object_id]]
            rotation = Rotation.from_quat(obj[3:])
            local = (obj[:3] + rotation.apply(self.site) - self.origin) @ self.basis
            returning = frame >= cfg.turn_time
            lead = cfg.turn_lead if returning else cfg.lead
            goal = cfg.return_load if returning else cfg.target_load
            xy = self.xy[min(frame + lead, len(self.xy) - 1)]
            tangent_gain = cfg.work_tangent * (cfg.turn_gain if returning else 1.)
            correction += _bound(tangent_gain * (plane @ (xy - local[:2])), .055)
            palm_offset = palm[:3] - nominal[self.position_ids]
            correction += cfg.direct_tangent * (plane @ (palm_offset @ plane))
            correction -= normal * np.clip(cfg.work_normal * (local[2] - cfg.work_clearance), -.015, .032)

            if cfg.normal_measure == "work_face":
                loads = np.asarray(recorder.work_load[-self.substeps:])
            else:
                loads = np.asarray(recorder.samples[-self.substeps:])[:, 1]
            mean_load = (loads[-1] if frame == cfg.onset else loads[9::10].mean()) / self.body_weight
            force_error = goal - mean_load
            self.pressure = np.clip(self.pressure + cfg.force_integral_gain * force_error, -.009, .030)
            correction -= normal * (self.pressure + cfg.plane_bias)
            correction += normal * cfg.direct_normal * float(palm_offset @ normal)
            correction -= normal * np.clip(cfg.force_p * force_error, -.015, .015)

            reference = Rotation.from_quat(self.tape["body_q"][frame + 1, self.object_id, 3:])
            mismatch = (reference * rotation.inv()).as_rotvec()
            turn += cfg.face_align * (mismatch - normal * (mismatch @ normal))
            vertices = rotation.apply(self.cloud)
            height = vertices @ normal
            weights = np.exp(-(height - height.min()) / .0015)
            lever = rotation.apply(self.site) - np.average(vertices, weights=weights, axis=0)
            turn += _bound(-cfg.rock * np.cross(lever, normal), .26)

        self.translation += _bound(_bound(correction, .065) - self.translation, cfg.work_slew)
        self.rotation += _bound(_bound(turn, .37) - self.rotation, .039)
        nominal[self.position_ids] += self.translation
        base = Rotation.from_rotvec(nominal[self.rotation_ids])
        nominal[self.rotation_ids] = (Rotation.from_rotvec(self.rotation) * base).as_rotvec()
        self.target = nominal

    def apply(self, state, control, nominal_effort):
        if self.target is None:
            return
        control.joint_target_pos.assign(self.target)
        if self.cfg.effort_blend:
            wrist = self.env.action.wrist
            wrist.apply_wrist_effort(state, control, control.joint_target_pos)
            effort = control.joint_f.numpy()
            ids = self.rotation_ids
            effort[ids] = nominal_effort[ids] + self.cfg.effort_blend * (effort[ids] - nominal_effort[ids])
            control.joint_f.assign(effort)

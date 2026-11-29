"""Verify the recorded solver commands with Newton's state conversion preserved."""

from __future__ import annotations

import mujoco
import newton
import numpy as np


class SolverTrace:
    """Observe the actual MuJoCo Warp inputs and outputs inside the frozen Newton task."""

    command_fields = ("ctrl", "qfrc_applied", "xfrc_applied")
    state_fields = ("qpos", "qvel")

    def __init__(self):
        self.commands = {field: [] for field in self.command_fields}
        self.before = {field: [] for field in self.state_fields}
        self.after = {field: [] for field in self.state_fields}
        self.warmstart = None
        self.env = None
        self.original_step = None

    def attach(self, env) -> None:
        self.env = env
        solver = env.solver
        if solver.use_mujoco_cpu or solver.update_data_interval != 1 or not solver.mjw_model.opt.run_collision_detection:
            raise ValueError("Expected the frozen Newton task with MuJoCo Warp and per-substep state conversion")
        self.original_step = solver._mujoco_warp_step
        solver._mujoco_warp_step = self._record_step

    def detach(self) -> None:
        if self.original_step is not None:
            self.env.solver._mujoco_warp_step = self.original_step
            self.original_step = None

    def _record_step(self):
        data = self.env.solver.mjw_data
        if self.warmstart is None:
            self.warmstart = data.qacc_warmstart.numpy().copy()
        for fields in (self.commands, self.before):
            for name, rows in fields.items():
                rows.append(getattr(data, name).numpy().copy())
        self.original_step()
        for name, rows in self.after.items():
            rows.append(getattr(data, name).numpy().copy())

    def verify_roundtrip(self, object_joint: str) -> dict:
        env = self.env
        env.reset(frame_id=0)
        solver = env.solver
        model = solver.mj_model
        wp_model = solver.mjw_model
        mjwarp = solver._mujoco_warp
        q, v = self.before["qpos"][0], self.before["qvel"][0]
        compiled_data = mujoco.MjData(model)
        compiled_data.qpos[:] = q[0]
        compiled_data.qvel[:] = v[0]
        compiled_data.ctrl[:] = self.commands["ctrl"][0][0]
        mujoco.mj_forward(model, compiled_data)
        data = mjwarp.put_data(
            model, compiled_data, nworld=1,
            nconmax=solver.mjw_data.naconmax, njmax=solver.mjw_data.njmax,
        )
        data.qacc_warmstart.assign(self.warmstart)
        wp_model.opt.timestep.fill_(env.sim_dt)
        before, after = env.state_0, env.state_1
        obj_joint = model.joint(object_joint).id
        obj_body = int(model.jnt_bodyid[obj_joint])
        obj_vel = int(model.jnt_dofadr[obj_joint])
        steps = len(self.commands["ctrl"])
        if np.any(model.actuator_trnid[:, 0] == obj_joint):
            raise ValueError("Replay model directly actuates the object")
        for index in range(steps):
            solver._update_mjc_data(data, solver.model, before)
            for key, rows in self.before.items():
                np.testing.assert_array_equal(getattr(data, key).numpy(), rows[index],
                                              err_msg=f"solver input {key} at substep {index + 1}")
            if (self.commands["qfrc_applied"][index][0, obj_vel:obj_vel + 6].any()
                    or self.commands["xfrc_applied"][index][0, obj_body].any()):
                raise ValueError(f"Applied force on the free object at substep {index + 1}")
            for key, rows in self.commands.items():
                getattr(data, key).assign(rows[index])
            solver._enable_rne_postconstraint(after)
            mjwarp.step(wp_model, data)
            for key, rows in self.after.items():
                np.testing.assert_array_equal(getattr(data, key).numpy(), rows[index],
                                              err_msg=f"solver output {key} at substep {index + 1}")
            solver._update_newton_state(solver.model, after, data, state_prev=before)
            if env.joint_actuator_limits is not None:
                env.joint_actuator_limits.enforce_velocity(after)
                newton.eval_fk(env.model, after.joint_q, after.joint_qd, after)
            before, after = after, before
        return dict(
            substeps=steps, physics_dt_s=env.sim_dt, mujoco_version=mujoco.__version__,
            state_conversion_interval=solver.update_data_interval,
            compared_fields=list(self.state_fields), pre_step_exact=True, post_step_exact=True,
            object_applied_force_zero=True,
        )

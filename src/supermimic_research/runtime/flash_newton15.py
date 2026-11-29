"""Keep the Wuji FlashCHORD 0.4.0 actuator and solver conventions on Newton 1.5."""

from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version

import warp as wp


_active = ContextVar("flashchord_newton15", default=False)


@wp.kernel
def _copy_ball_effort(
    joint_f: wp.array(dtype=float),
    joint_type: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    body_flags: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    mj_qd_start: wp.array(dtype=int),
    joints_per_world: int,
    ball_type: int,
    kinematic_flag: int,
    qfrc: wp.array2d(dtype=float),
):
    world, slot = wp.tid()
    joint = world * joints_per_world + slot
    dest = mj_qd_start[slot]
    if dest >= 0 and joint_type[joint] == ball_type:
        if (body_flags[joint_child[joint]] & kinematic_flag) == 0:
            src = joint_qd_start[joint]
            for axis in range(3):
                qfrc[world, dest + axis] = joint_f[src + axis]


@wp.kernel
def _direct_joint_limit_solref(
    mj_jnt_to_dof: wp.array2d(dtype=int),
    limit_stiffness: wp.array(dtype=float),
    limit_damping: wp.array(dtype=float),
    solref: wp.array2d(dtype=wp.vec2),
):
    world, joint = wp.tid()
    dof = mj_jnt_to_dof[world, joint]
    if dof >= 0 and limit_stiffness[dof] > 0.0:
        solref[world, joint] = wp.vec2(-limit_stiffness[dof], -limit_damping[dof])


def preserve_solver_conventions(solver):
    """Apply the selected compatibility profile to a constructed Wuji solver."""
    if not _active.get():
        return solver

    import newton

    if solver.use_mujoco_cpu or solver.model.use_coord_layout_targets:
        raise ValueError("The migration profile requires MuJoCo Warp and legacy DOF targets")
    model, warp_model = solver.model, solver.mjw_model

    def restore_limits():
        # Newton 1.2 ignored shape_gap and used direct stiffness/damping for limits.
        warp_model.geom_gap.zero_()
        mapping = solver.mjc_jnt_to_newton_dof
        wp.launch(
            _direct_joint_limit_solref, dim=mapping.shape,
            inputs=[mapping, model.joint_limit_ke, model.joint_limit_kd, warp_model.jnt_solref],
            device=model.device,
        )

    restore_limits()
    original_notify = solver.notify_model_changed
    original_control = solver._apply_mjc_control

    def notify(*args, **kwargs):
        result = original_notify(*args, **kwargs)
        restore_limits()
        return result

    def control(model, state, command, data):
        original_control(model, state, command, data)
        if command is not None and command.joint_f is not None:
            # FlashCHORD 0.4 saved the ball-wrist effort in MuJoCo DOF
            # coordinates. Do not rotate it again under the newer Newton API.
            joint_count = model.joint_count // data.nworld
            wp.launch(
                _copy_ball_effort, dim=(data.nworld, joint_count),
                inputs=[
                    command.joint_f, model.joint_type, model.joint_child, model.body_flags,
                    model.joint_qd_start, solver.mj_qd_start, joint_count,
                    int(newton.JointType.BALL), int(newton.BodyFlags.KINEMATIC),
                    data.qfrc_applied,
                ],
                device=model.device,
            )

    solver.notify_model_changed = notify
    solver._apply_mjc_control = control
    return solver


@contextmanager
def legacy_dof_targets():
    """Keep the saved FlashCHORD command bus in DOF order on Newton 1.5.2.

    The builder's position target storage always uses coordinate order. Its
    projection, rather than a rename, drops quaternion padding for the scalar
    targets consumed by the legacy Wuji reference binder. The finalized model
    and control use the legacy DOF layout selected at construction.
    """
    import newton

    if version("newton") != "1.5.2" or version("mujoco-warp") != "3.11.0":
        raise ValueError("The calibrated FlashCHORD compatibility profile requires Newton 1.5.2 and Warp 3.11.0")

    aliases = [(newton.ModelBuilder, "joint_target_pos", lambda builder: builder._project_target_q_to_dof())]
    aliases.extend((cls, "joint_target_pos", lambda obj: obj.joint_target_q)
                   for cls in (newton.Model, newton.Control))
    aliases.extend((cls, "joint_target_vel", lambda obj: obj.joint_target_qd)
                   for cls in (newton.ModelBuilder, newton.Model, newton.Control))
    saved = [(cls, name, vars(cls)[name]) for cls, name, _ in aliases]
    coordinate_layout = newton.use_coord_layout_targets
    newton.use_coord_layout_targets = False
    profile = _active.set(True)
    try:
        for cls, name, getter in aliases:
            setattr(cls, name, property(getter))
        yield
    finally:
        for cls, name, descriptor in saved:
            setattr(cls, name, descriptor)
        newton.use_coord_layout_targets = coordinate_layout
        _active.reset(profile)

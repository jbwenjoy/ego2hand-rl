"""Upload the compiled scene to mjlab while preserving its solver options."""

from __future__ import annotations

import mujoco
import mujoco_warp
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
import torch
import warp as wp

from ego2hand_rl.assets.scenes.mujoco import Binding
from ego2hand_rl.envs.integrity import PhysicsStepError
from ego2hand_rl.utils.tensors import restore, snapshot


def make_sim(model: mujoco.MjModel, worlds: int, device: str, nconmax: int, njmax: int) -> Simulation:
    wp.init()
    if torch.device(device).type == "cuda":
        # Step captures and PyTorch writes must share a stream on the selected device.
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(device)))
    opt = model.opt
    try:
        integrator = {
            mujoco.mjtIntegrator.mjINT_EULER: "euler",
            mujoco.mjtIntegrator.mjINT_IMPLICITFAST: "implicitfast",
        }[opt.integrator]
        cone = {mujoco.mjtCone.mjCONE_PYRAMIDAL: "pyramidal", mujoco.mjtCone.mjCONE_ELLIPTIC: "elliptic"}[opt.cone]
        jacobian = {
            mujoco.mjtJacobian.mjJAC_AUTO: "auto", mujoco.mjtJacobian.mjJAC_DENSE: "dense",
            mujoco.mjtJacobian.mjJAC_SPARSE: "sparse",
        }[opt.jacobian]
        solver = {
            mujoco.mjtSolver.mjSOL_NEWTON: "newton", mujoco.mjtSolver.mjSOL_CG: "cg",
        }[opt.solver]
    except KeyError as error:
        raise ValueError("Compiled scene has solver settings unsupported by this Warp profile") from error
    return Simulation(
        worlds,
        SimulationCfg(
            nconmax=nconmax, njmax=njmax,
            mujoco=MujocoCfg(
                timestep=opt.timestep, integrator=integrator, impratio=opt.impratio, cone=cone,
                jacobian=jacobian, solver=solver, iterations=opt.iterations, tolerance=opt.tolerance,
                ls_iterations=opt.ls_iterations, ls_tolerance=opt.ls_tolerance,
                ccd_iterations=opt.ccd_iterations, gravity=tuple(opt.gravity),
            ),
        ),
        model=model, device=device,
    )


@wp.kernel
def _check_step(
    time: wp.array[float],
    previous: wp.array[float],
    contact_count: wp.array[int],
    constraint_count: wp.array[int],
    failures: wp.array2d[int],
    contact_capacity: int,
    constraint_capacity: int,
    timestep: float,
    tolerance_scale: float,
    substep: int,
):
    world = wp.tid()
    now = time[world]
    then = previous[world]
    expected = then + timestep
    tolerance = tolerance_scale * wp.max(wp.abs(expected), timestep)
    if not wp.isfinite(now) or now <= then or wp.abs(now - expected) > tolerance:
        if failures[world, 0] == 0:
            failures[world, 0] = substep
    if contact_count[0] >= contact_capacity or constraint_count[world] >= constraint_capacity:
        if failures[world, 1] == 0:
            failures[world, 1] = substep
    previous[world] = now


class WarpStepGuard:
    """Latch clock and capacity failures on-device between control boundaries."""

    def __init__(self, sim: Simulation):
        self.sim = sim
        self.previous = sim.data.time.clone()
        self.failures = torch.zeros((sim.num_envs, 2), dtype=torch.int32, device=sim.device)
        self.previous_wp = wp.from_torch(self.previous)
        self.failures_wp = wp.from_torch(self.failures)
        self.tolerance_scale = 4 * torch.finfo(self.previous.dtype).eps
        self.contact_capacity = sim.wp_data.contact.geom.shape[0]
        self.constraint_capacity = sim.cfg.njmax
        self.substep = 0

    def reset(self, ids: torch.Tensor) -> None:
        self.verify()
        self.previous[ids] = self.sim.data.time[ids]

    def step(self) -> None:
        sim = self.sim
        sim.step()
        self.substep += 1
        wp.launch(
            _check_step, dim=sim.num_envs, device=sim.wp_device,
            inputs=[
                sim.wp_data.time, self.previous_wp, sim.wp_data.nacon, sim.wp_data.nefc, self.failures_wp,
                self.contact_capacity, self.constraint_capacity, sim.mj_model.opt.timestep, self.tolerance_scale,
                self.substep,
            ],
        )

    def verify(self) -> None:
        if bool(self.failures.any()):
            failures = self.failures.cpu().tolist()
            step, world, kind = min(
                (step, world, kind) for world, row in enumerate(failures) for kind, step in enumerate(row) if step
            )
            reason = ("clock discontinuity", "contact or constraint capacity reached")[kind]
            raise PhysicsStepError(f"Warp physics {reason} in world {world} at substep {step}")


def _check_capacity(sim: Simulation) -> None:
    data = sim.data
    if bool((data.nacon >= sim.wp_data.contact.geom.shape[0]).any() or (data.nefc >= sim.cfg.njmax).any()):
        raise PhysicsStepError("Warp physics reached a contact or constraint capacity")


@wp.kernel
def _reduce_contacts(
    count: wp.array[int],
    world: wp.array[int],
    geometry: wp.array[wp.vec2i],
    distance: wp.array[float],
    frame: wp.array[wp.mat33],
    wrench: wp.array[wp.spatial_vector],
    is_object: wp.array[int],
    is_hand: wp.array[int],
    up: wp.vec3,
    measure_upward: bool,
    table: int,
    output: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    world_id = world[i]
    pair = geometry[i]
    if pair[0] < 0 or pair[1] < 0:
        return
    first_object = is_object[pair[0]] != 0
    second_object = is_object[pair[1]] != 0
    if first_object != second_object:
        other = pair[0] if second_object else pair[1]
        normal = wp.max(wrench[i][0], 0.0)
        wp.atomic_max(output, world_id, 3, -distance[i])
        if other == table:
            wp.atomic_add(output, world_id, 1, normal)
        elif is_hand[other] != 0:
            wp.atomic_add(output, world_id, 0, normal)
            wp.atomic_add(output, world_id, 2, 1.0)
            if measure_upward:
                local_force = wp.vec3(wrench[i][0], wrench[i][1], wrench[i][2])
                force_on_second = wp.transpose(frame[i]) * local_force
                direction = 1.0 if second_object else -1.0
                wp.atomic_add(output, world_id, 5, direction * wp.dot(up, force_on_second))
    elif not (first_object or second_object) and pair[0] != table and pair[1] != table:
        wp.atomic_max(output, world_id, 4, -distance[i])


class WarpContacts:
    """Hand and table normal loads, hand contact count, object and self overlap."""

    def __init__(self, sim: Simulation, binding: Binding):
        self.sim = sim
        self.binding = binding
        capacity = sim.wp_data.contact.geom.shape[0]
        device = sim.device
        self.ids = wp.from_torch(torch.arange(capacity, device=device, dtype=torch.int32))
        self.wrenches = wp.zeros(capacity, dtype=wp.spatial_vector, device=device)
        self.is_object = torch.zeros(sim.mj_model.ngeom, dtype=torch.int32, device=device)
        self.is_object[binding.object_geoms.tolist()] = 1
        self.is_hand = torch.ones_like(self.is_object)
        self.measure_upward = binding.hand_geoms is not None
        if self.measure_upward:
            self.is_hand.zero_()
            self.is_hand[binding.hand_geoms.tolist()] = 1
        gravity = sim.mj_model.opt.gravity
        self.up = wp.vec3(*(-gravity / (gravity @ gravity) ** 0.5).tolist())
        self.result = torch.zeros((sim.num_envs, 6), device=device)
        self.result_wp = wp.from_torch(self.result)
        self.is_object_wp = wp.from_torch(self.is_object)
        self.is_hand_wp = wp.from_torch(self.is_hand)

    def measure(self) -> torch.Tensor:
        sim = self.sim
        contacts = sim.wp_data.contact
        self.result.zero_()
        with wp.ScopedDevice(sim.wp_device):
            mujoco_warp.contact_force(sim.wp_model, sim.wp_data, self.ids, False, self.wrenches)
            wp.launch(
                _reduce_contacts, dim=len(self.ids), device=sim.wp_device,
                inputs=[
                    sim.wp_data.nacon, contacts.worldid, contacts.geom, contacts.dist, contacts.frame,
                    self.wrenches, self.is_object_wp, self.is_hand_wp, self.up, self.measure_upward,
                    self.binding.table_geom, self.result_wp,
                ],
            )
        return self.result

    def check_capacity(self) -> None:
        _check_capacity(self.sim)


_SIM_STATE = ("time", "qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart")


class WarpBackend:
    """Batched physics with device-local state, commands and integrity checks."""

    def __init__(self, model, worlds: int, device: str, nconmax: int, njmax: int):
        self.sim = make_sim(model, worlds, device, nconmax, njmax)
        self.data = self.sim.data
        self.guard = WarpStepGuard(self.sim)

    def reset(self, ids) -> None:
        self.sim.reset(ids)
        self.guard.reset(ids)

    def set_state(self, ids, positions, velocities, targets) -> None:
        self.data.qpos[ids] = positions
        self.data.qvel[ids] = velocities
        self.data.ctrl[ids] = targets
        self.data.qfrc_applied[ids] = 0.0

    def write_controls(self, targets) -> None:
        self.data.ctrl.copy_(targets)

    def apply_wrist_effort(self, dofs, wrench) -> None:
        self.data.qfrc_applied[:, dofs].copy_(wrench)

    def wrist_state(self, binding):
        return (self.data.qpos[:, binding.wrist_pos], self.data.qvel[:, binding.wrist_dof],
                self.data.subtree_com[:, binding.wrist_body])

    def step(self) -> None:
        self.guard.step()

    def finish_interval(self) -> None:
        self.guard.verify()
        self.sim.forward()
        _check_capacity(self.sim)

    def joint_state(self, binding):
        return self.data.qpos[:, binding.qpos], self.data.qvel[:, binding.qvel]

    def body_pose(self, body_id: int):
        return torch.cat((self.data.xpos[:, body_id], self.data.xquat[:, body_id]), dim=-1)

    def snapshot(self) -> dict:
        return snapshot(self.data, _SIM_STATE)

    def restore(self, physics: dict, substeps: int, ids) -> None:
        restore(self.data, _SIM_STATE, physics)
        self.guard.substep = substeps
        self.sim.forward()
        self.data.qacc_warmstart.copy_(physics["qacc_warmstart"])
        self.guard.reset(ids)


class WarpReplay:
    def __init__(self, model, binding, command, device, nconmax, njmax, *, refresh="forward"):
        physics = WarpBackend(model, 1, device, nconmax, njmax)
        self.sim = physics.sim
        self.contacts = WarpContacts(self.sim, binding)
        self.guard = physics.guard
        self.binding = binding
        self.refresh = refresh
        array = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.sim.data.qpos[0].copy_(array(command.qpos[0]))
        self.sim.data.qvel[0].copy_(array(command.qvel[0]))
        self.sim.data.ctrl[0].copy_(array(command.initial_ctrl))
        self.ctrl, self.wrist = array(command.ctrl), array(command.wrist)
        self.joint_range = array(model.jnt_range[model.actuator_trnid[:, 0]])
        self.finger_q = binding.finger_q.tolist()
        self.summary = torch.empty(7, device=device)
        self.substep = 0
        self.sim.forward()

    def step(self, _ctrl, _wrist) -> np.ndarray:
        self.sim.data.ctrl[0].copy_(self.ctrl[self.substep])
        if self.binding.wrist_dof is not None:
            self.sim.data.qfrc_applied[0, self.binding.wrist_dof].copy_(self.wrist[self.substep])
        self.guard.step()
        self.guard.verify()
        self.substep += 1
        contacts = self.contacts.measure()[0]
        self.summary[:5].copy_(contacts[:5])
        self.summary[6] = contacts[5]
        q = self.sim.data.qpos[0, self.finger_q]
        self.summary[5] = (self.joint_range[:, 0] - q).maximum(q - self.joint_range[:, 1]).amax().clamp_min(0)
        return self.summary.cpu().numpy().copy()

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.refresh == "forward":
            self.sim.forward()
        else:
            with wp.ScopedDevice(self.sim.wp_device):
                mujoco_warp.kinematics(self.sim.wp_model, self.sim.wp_data)
        self.contacts.check_capacity()
        data = self.sim.data
        return tuple(
            array.cpu().numpy().copy()
            for array in (data.qpos[0], data.qvel[0], data.site_xpos[0, self.binding.tip_sites])
        )

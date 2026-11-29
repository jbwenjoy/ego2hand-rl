"""Upload the compiled scene to mjlab while preserving its solver options."""

from __future__ import annotations

import mujoco
import mujoco_warp
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
import torch
import warp as wp

from .reference import Binding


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
def _reduce_contacts(
    count: wp.array[int],
    world: wp.array[int],
    geometry: wp.array[wp.vec2i],
    distance: wp.array[float],
    wrench: wp.array[wp.spatial_vector],
    is_object: wp.array[int],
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
        else:
            wp.atomic_add(output, world_id, 0, normal)
            wp.atomic_add(output, world_id, 2, 1.0)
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
        self.result = torch.zeros((sim.num_envs, 5), device=device)
        self.result_wp = wp.from_torch(self.result)
        self.is_object_wp = wp.from_torch(self.is_object)

    def measure(self) -> torch.Tensor:
        sim = self.sim
        contacts = sim.wp_data.contact
        self.result.zero_()
        with wp.ScopedDevice(sim.wp_device):
            mujoco_warp.contact_force(sim.wp_model, sim.wp_data, self.ids, False, self.wrenches)
            wp.launch(
                _reduce_contacts, dim=len(self.ids), device=sim.wp_device,
                inputs=[
                    sim.wp_data.nacon, contacts.worldid, contacts.geom, contacts.dist,
                    self.wrenches, self.is_object_wp, self.binding.table_geom, self.result_wp,
                ],
            )
        return self.result

    def check_capacity(self) -> None:
        data = self.sim.data
        if bool((data.nacon >= len(self.ids)).any() or (data.nefc >= self.sim.cfg.njmax).any()):
            raise RuntimeError("Physics reached a contact or constraint capacity. Increase the explicit scene capacity.")

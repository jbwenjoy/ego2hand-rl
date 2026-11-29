"""Six-millisecond box and support contacts for the declared single-object comparison."""
from dataclasses import dataclass
import numpy as np

from .flash_solver import WujiSimConfig


@dataclass
class CartonContact6Config(WujiSimConfig):
    """Apply the registered box and table geometry settings before native CUDA capture."""


@dataclass
class Hand12Carton6Config(CartonContact6Config):
    """12 ms / 1.5 hand and 6 ms / 1 object and table contacts."""


def configure_hand_contacts(env, milliseconds, damping_ratio):
    solver = env.solver
    model = solver.mj_model
    hand = env.scene.layout.hand("right")
    shapes = {shape for link in hand.link_geometry for shape in link.shape_ids}
    mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
    geoms = [i for i, shape in enumerate(mapping) if shape in shapes
             and (model.geom_contype[i] or model.geom_conaffinity[i])]
    if len(geoms) != 21:
        raise ValueError(f"Expected 21 Wuji collision geoms, got {len(geoms)}")
    values = solver.mjw_model.geom_solref.numpy().copy()
    np.testing.assert_allclose(values[:, geoms, 0], .020, rtol=0, atol=1e-8)
    np.testing.assert_allclose(values[:, geoms, 1], 1.5, rtol=0, atol=1e-8)
    values[:, geoms] = [milliseconds / 1000, damping_ratio]
    solver.mjw_model.geom_solref.assign(values)
    model.geom_solref[geoms] = [milliseconds / 1000, damping_ratio]
    np.testing.assert_array_equal(solver.mjw_model.geom_solref.numpy(), values)
    solver.wuji_conditioning.update(hand_geom_solref_ms=milliseconds,
                                    hand_damping_ratio=damping_ratio, hand_contact_geoms=geoms)


def apply_contact_profile(env):
    if isinstance(env.config.sim, CartonContact6Config):
        configure_carton_contacts(env, 6)
    if isinstance(env.config.sim, Hand12Carton6Config):
        configure_hand_contacts(env, 12, 1.5)


def configure_carton_contacts(env, milliseconds):
    solver=env.solver
    model=solver.mj_model
    mapping=solver.mjc_geom_to_newton_shape.numpy()[0]
    obj=set(env.scene.objects[0].shapes.ids())
    table=set(env.scene.support.shapes.ids())
    def geometry(shapes):
        geoms=[i for i,s in enumerate(mapping) if s in shapes and (model.geom_contype[i] or model.geom_conaffinity[i])]
        if not geoms:
            raise ValueError("Expected at least one collision-enabled geometry")
        return geoms
    geoms=geometry(obj)+geometry(table)
    native=solver.mjw_model.geom_solref.numpy().copy()
    np.testing.assert_allclose(native[:,geoms,0],.020,atol=1e-8,rtol=0)
    np.testing.assert_allclose(native[:,geoms,1],1.)
    native[:,geoms]=[milliseconds/1000,1.]
    solver.mjw_model.geom_solref.assign(native)
    model.geom_solref[geoms]=[milliseconds/1000,1.]
    np.testing.assert_array_equal(native,solver.mjw_model.geom_solref.numpy())
    solver.wuji_conditioning=dict(solver.wuji_conditioning,box_table_geom_solref_ms=milliseconds,
        compiled_contact_geoms=geoms,attribute_world_rows=len(native))

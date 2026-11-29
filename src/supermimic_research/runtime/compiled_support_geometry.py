"""Read collision support graphs in the rigid object's frame after MuJoCo compilation."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def mesh_support_vertices(model, geom):
    if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError("Expected a compiled mesh collision geometry")
    mesh = model.geom_dataid[geom]
    start, size = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    points = model.mesh_vert[start:start + size]
    graph = model.mesh_graphadr[mesh]
    if graph >= 0:
        count = model.mesh_graph[graph]
        ids = model.mesh_graph[graph + 2 + count:graph + 2 + 2 * count]
        if count < 4 or ids.min() < 0 or ids.max() >= size:
            raise ValueError("Invalid compiled mesh adjacency graph")
        points = points[ids]
    rot = Rotation.from_quat(model.geom_quat[geom], scalar_first=True)
    return rot.apply(points) + model.geom_pos[geom]


def object_support_parts(env):
    obj, = env.scene.objects
    ids = set(obj.shapes.ids())
    model = env.solver.mj_model
    mapping = env.solver.mjc_geom_to_newton_shape.numpy()[0]
    geoms = [i for i, shape in enumerate(mapping) if shape in ids and
             (model.geom_contype[i] or model.geom_conaffinity[i])]
    if not geoms or len(set(model.geom_bodyid[geoms])) != 1:
        raise ValueError("Expected collision parts on one rigid body")
    return [mesh_support_vertices(model, geom) for geom in geoms]

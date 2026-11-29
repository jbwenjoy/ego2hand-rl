"""Source-only relations for five fingertips and an optional rigid tool working point."""
import numpy as np

from supermimic_research.assets.proximity import SurfaceQuery

SLOTS = ("thumb", "index", "middle", "ring", "little", "working_point")
FIELDS = ("applicable", "proximity", "gap_m", "x_m", "y_m", "z_m",
          "nx", "ny", "nz", "vx_mps", "vy_mps", "vz_mps")


def plane_coordinates(positions, normal, point, object_axes):
    normal = np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    axis = object_axes[:,np.argmin(np.abs(normal @ object_axes))]
    x = axis - normal * (axis @ normal)
    x /= np.linalg.norm(x)
    basis = np.column_stack([x, np.cross(normal, x), normal])
    return (positions - point) @ basis, basis


def source_relations(poses, tips, mesh, times, *, near_m, far_m, working_point=None,
                     support_normal=None, support_point=None):
    poses, tips, times = map(np.asarray, (poses, tips, times))
    n = len(times)
    if poses.shape != (n,4,4) or tips.shape != (n,5,3) or n < 2 or not np.all(np.diff(times)>0):
        raise ValueError("Expected synchronized, ordered 6D poses and world-space fingertips")
    if not (0 <= near_m < far_m):
        raise ValueError("Invalid geometric proximity bands")
    features = np.zeros((n,len(SLOTS),len(FIELDS)),dtype=float)
    local = (tips - poses[:,None,:3,3]) @ poses[:,:3,:3]
    projected, distances, ids, _ = SurfaceQuery(mesh.vertices,mesh.faces).nearest(local.reshape(-1,3),chunk=32)
    features[:,:5,0] = 1
    features[:,:5,2] = distances.reshape(n,5)
    features[:,:5,3:6] = local
    features[:,:5,6:9] = mesh.face_normals[ids].reshape(n,5,3)
    args = [v is not None for v in (working_point,support_normal,support_point)]
    if any(args) and not all(args):
        raise ValueError("Working-point relation needs its asset anchor and a target surface")
    basis = np.eye(3)
    if all(args):
        world = poses[:,:3,:3] @ working_point + poses[:,:3,3]
        table,basis = plane_coordinates(world,support_normal,support_point,poses[0,:3,:3])
        features[:,5,0] = 1
        features[:,5,2] = table[:,2]
        features[:,5,3:6] = table
        features[:,5,8] = 1
    features[:,:,1] = features[:,:,0] * np.clip((far_m-np.abs(features[:,:,2]))/(far_m-near_m),0,1)
    lo = np.maximum(0,np.arange(n)-2)
    hi = np.minimum(n-1,np.arange(n)+2)
    features[:,:,9:12] = (features[hi,:,3:6]-features[lo,:,3:6])/(times[hi]-times[lo])[:,None,None]
    if not np.isfinite(features).all():
        raise ValueError("Non-finite source relation")
    return features.astype(np.float32),projected.reshape(n,5,3),basis


def tangent_path_metrics(source, actual, valid_intervals):
    """Time-aligned signed progress and error, restricted to proposed working intervals."""
    if source.shape!=actual.shape or source.ndim!=2 or source.shape[1]!=2:
        raise ValueError("Require two synchronized planar paths")
    reference=np.diff(source,axis=0)[valid_intervals]
    observed=np.diff(actual,axis=0)[valid_intervals]
    energy=np.square(reference).sum()
    if not energy>0:
        raise ValueError("No measurable reference stroke")
    return dict(reference_travel_m=float(np.linalg.norm(reference,axis=1).sum()),
                actual_travel_m=float(np.linalg.norm(observed,axis=1).sum()),
                directional_progress=float((reference*observed).sum()/energy),
                interval_displacement_rms_m=float(np.sqrt(np.square(observed-reference).sum(axis=1).mean())))

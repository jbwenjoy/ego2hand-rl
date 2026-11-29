"""Bound distance between convex hulls of two vertex sets in the same coordinate frame."""
from itertools import combinations

import numpy as np


def _closest_simplex(points):
    best_norm = np.inf
    best = None
    for count in range(1,min(4,len(points))+1):
        for subset in combinations(range(len(points)),count):
            vertices = points[list(subset)]
            axes = vertices[1:] - vertices[0]
            weights = np.linalg.lstsq(axes.T,-vertices[0],rcond=None)[0]
            barycentric = np.r_[1-weights.sum(),weights]
            if barycentric.min() < -1e-10:
                continue
            barycentric = np.maximum(0,barycentric)
            closest = (barycentric/barycentric.sum()) @ vertices
            squared = closest @ closest
            if squared < best_norm:
                best_norm = squared
                best = (vertices[barycentric>0],closest)
    return best


def convex_distance_bounds(a,b,tolerance=.00005):
    """Use supporting planes for lower bounds and convex combinations for upper bounds."""
    point = a[0]-b[0]
    simplex = point[None,:]
    lower = 0.
    for _ in range(128):
        upper = float(np.linalg.norm(point))
        if upper-lower <= tolerance:
            break
        axis = point/upper
        support = a[np.argmin(a@axis)] - b[np.argmax(b@axis)]
        lower = max(lower,float(support@axis))
        if upper-lower <= tolerance:
            break
        simplex,point = _closest_simplex(np.vstack((simplex,support)))
    return lower,float(np.linalg.norm(point))

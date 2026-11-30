"""Conversions between poses at the simulator boundary."""

import numpy as np
from scipy.spatial.transform import Rotation


def matrix_to_pose(transforms: np.ndarray) -> np.ndarray:
    """Convert homogeneous transforms to xyz and wxyz quaternion rows."""
    return np.column_stack(
        (transforms[:, :3, 3], Rotation.from_matrix(transforms[:, :3, :3]).as_quat(scalar_first=True))
    )

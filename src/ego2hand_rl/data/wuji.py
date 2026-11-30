"""Wuji Hand 2 right-hand retargeting from ordered 21-point tracks."""

import numpy as np


def right_hand_angles(keypoints_m):
    try:
        from wuji_sdk import Handedness, HandModel, RetargetSession
    except ModuleNotFoundError as exc:
        if exc.name != "wuji_sdk":
            raise
        raise RuntimeError("Install ego2hand-rl[retarget] to prepare references with hand keypoints") from exc

    points = np.asarray(keypoints_m, dtype=np.float32)
    if points.ndim != 3 or points.shape[1:] != (21, 3) or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a finite, nonempty sequence of wrist and five four-landmark fingers in metres")
    session = RetargetSession.for_hand(HandModel.WujiHand2, side=Handedness.Right)
    angles = np.stack([session.step(np.ascontiguousarray(frame)).copy() for frame in points])
    if angles.shape != (len(points), 20) or not np.isfinite(angles).all():
        raise ValueError("Invalid Wuji SDK firmware-order output")
    return angles


def retarget_fingers(keypoints, finger_names, limits):
    """Map firmware-order angles to the bound model's actuator order."""
    firmware = [f"right_finger{digit}_joint{joint}" for digit in range(1, 6) for joint in range(1, 5)]
    if len(finger_names) != 20 or set(finger_names) != set(firmware):
        raise ValueError("The keypoint adapter requires the named Wuji Hand 2 right-hand joint layout")
    angles = right_hand_angles(keypoints).astype(float)
    targets = angles[:, [firmware.index(name) for name in finger_names]]
    return np.clip(targets, limits[:, 0], limits[:, 1])

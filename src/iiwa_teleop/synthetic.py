"""A synthetic moving hand, to run the teleop without a headset."""

import numpy as np
from scipy.spatial.transform import Rotation

from iiwa_teleop.hand import INDEX_BASE, INDEX_KNUCKLE, INDEX_TIP, LITTLE_KNUCKLE, fingertip_pose


def pointing_hand(side: str = "right") -> np.ndarray:
    """(25, 3) joints of a hand pointing along +x, palm down (z up), fingertip at the origin.

    Only the joints that ``fingertip_pose`` uses are filled in."""
    thumb_side = 1.0 if side == "right" else -1.0  # +y is left
    points = np.zeros((25, 3))
    points[INDEX_TIP] = [0.0, 0.0, 0.0]
    points[INDEX_BASE] = [-0.045, 0.0, 0.0]
    points[INDEX_KNUCKLE] = [-0.09, 0.0, 0.0]
    points[LITTLE_KNUCKLE] = [-0.10, -0.06 * thumb_side, -0.005]
    return points


class SyntheticHand:
    """Fingertip on a slow 3D curve around ``center`` (robot base frame), tilting as it moves.

    The user stands opposite the robot, so the finger points back towards the robot's base.
    At time 0 it is at the flange in the home pose, so the teleop engages."""

    def __init__(self, world_from_robot: np.ndarray, side: str = "right", center=(0.5, 0.0, 0.2)):
        self.world_from_robot = world_from_robot
        self.side = side
        self.center = np.asarray(center)
        self.points = pointing_hand(side)

    def __call__(self, now: float) -> np.ndarray:
        w = 2 * np.pi * now / 8.0
        offset = [0.05 * np.sin(2 * w), 0.15 * np.sin(w), 0.08 * (np.cos(w) - 1)]
        R = Rotation.from_euler("ZYX", [np.pi + 0.4 * np.sin(w), np.pi / 4 + 0.4 * np.sin(2 * w), 0.3 * np.sin(w)]).as_matrix()
        robot = self.points @ R.T + self.center + offset
        world = robot @ self.world_from_robot[:3, :3].T + self.world_from_robot[:3, 3]
        return fingertip_pose(world, self.side)

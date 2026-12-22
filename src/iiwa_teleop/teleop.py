"""Fingertip poses in the AVP world -> smooth flange targets -> simulated iiwa."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from iiwa_teleop.ik import ArmIK
from iiwa_teleop.scene import FLANGE_SITE, HOME, load_model

CONTROL_DT = 0.01  # [s]


def placement(x: float, y: float, z: float, yaw_deg: float) -> np.ndarray:
    """(4, 4) pose of the robot base in the AVP world."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    T[:3, 3] = [x, y, z]
    return T


def place_in_front(head: np.ndarray) -> list[float]:
    """[x, y, z, yaw_deg] for ``placement``: the robot stands in front of the user and faces them,
    with the flange (home pose) within easy reach.

    ``head``: (4, 4) head pose from avp_stream (x right, y forward, z up). It is used instead of
    the headset's world axes, which depend on how the user stood when the origin was set.
    """
    reach, below_eyes = 0.45, 0.45  # [m] flange in front of / below the eyes
    # Flange in the robot base frame in the home pose. Further from the base joint 6 hits its
    # limit when the finger points at the robot, closer the elbow does.
    flange_x, flange_z = 0.5, 0.2
    right = head[:3, 0]
    yaw = np.arctan2(right[0], -right[1])  # forward = up x right; also fine when looking down
    x, y = head[:2, 3] + (reach + flange_x) * np.array([np.cos(yaw), np.sin(yaw)])
    z = np.clip(head[2, 3] - below_eyes - flange_z, 0.3, 1.0)
    return [float(x), float(y), float(z), float(np.degrees(yaw) % 360 - 180)]


def interpolate(A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    """Pose between A (alpha = 0) and B (alpha = 1)."""
    T = np.eye(4)
    T[:3, 3] = A[:3, 3] + alpha * (B[:3, 3] - A[:3, 3])
    delta = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
    T[:3, :3] = A[:3, :3] @ Rotation.from_rotvec(alpha * delta).as_matrix()
    return T


class Teleop:
    # The robot only starts following when the fingertip is this close to the flange.
    ENGAGE_DISTANCE = 0.05  # [m]
    ENGAGE_ANGLE = np.radians(30)  # [rad] whole orientation, including roll

    # Average speed for blending onto the hand after it engages, to close the remaining distance.
    BLEND_SPEED = 0.5  # [m/s]
    BLEND_TURN_SPEED = np.radians(120)  # [rad/s]

    def __init__(self, world_from_robot: np.ndarray, smoothing: float = 0.2, joint_speed: float = 1.0):
        self.robot_from_world = np.linalg.inv(world_from_robot)
        self.smoothing = smoothing  # low-pass on the target per step (0 = off, ->1 = slow)
        self.model = load_model(base_height=world_from_robot[2, 3])
        self.data = mujoco.MjData(self.model)
        self.ik = ArmIK(self.model, joint_speed=joint_speed)
        self.substeps = round(CONTROL_DT / self.model.opt.timestep)
        # The position servos have velocity damping towards zero (force = kp (ctrl - q) - kv dq),
        # so they trail a moving target by kv / kp seconds. Commanding that much ahead cancels it.
        self.lead = -self.model.actuator_biasprm[:, 2] / self.model.actuator_gainprm[:, 0]
        self.paused = False
        self.steps_following = self.steps_at_speed_limit = 0  # for the lag report
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key(HOME).id)
        mujoco.mj_forward(self.model, self.data)
        self.ik.reset()
        self._release()

    def _release(self) -> None:
        self.target: np.ndarray | None = None  # flange target in the robot base frame
        self._start = self.ik.pose()
        self._elapsed = 0.0
        self._blend_time = 0.0  # [s] set when the hand engages
        self.offset: tuple[float, float] | None = None  # [m], [rad] fingertip to flange while waiting

    @property
    def tracking(self) -> bool:
        return self.target is not None

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def flange_pose(self) -> np.ndarray:
        """(4, 4) flange pose of the simulated robot, in the robot base frame."""
        site = self.data.site(FLANGE_SITE)
        T = np.eye(4)
        T[:3, :3] = site.xmat.reshape(3, 3)
        T[:3, 3] = site.xpos
        return T

    def _try_engage(self, goal: np.ndarray) -> None:
        distance = float(np.linalg.norm(goal[:3, 3] - self._start[:3, 3]))
        angle = float(Rotation.from_matrix(self._start[:3, :3].T @ goal[:3, :3]).magnitude())
        self.offset = distance, angle
        if distance <= self.ENGAGE_DISTANCE and angle <= self.ENGAGE_ANGLE:
            self._blend_time = max(distance / self.BLEND_SPEED, angle / self.BLEND_TURN_SPEED)
            self.target = self._start.copy()

    def step(self, fingertip: np.ndarray | None) -> None:
        """One control step. ``fingertip``: pose in the AVP world, None if the hand isn't tracked.

        The arm holds still until the fingertip is at the flange with a similar orientation, and
        again after tracking was lost or paused."""
        if fingertip is None or self.paused:
            if self.tracking:
                self._release()
            self.offset = None
        elif not self.tracking:
            self._try_engage(self.robot_from_world @ fingertip)
        if not self.tracking:
            q, dq = self.ik.q, np.zeros(self.model.nv)
        else:
            goal = self.robot_from_world @ fingertip
            self._elapsed += CONTROL_DT
            if self._elapsed < self._blend_time:
                s = self._elapsed / self._blend_time
                goal = interpolate(self._start, goal, s * s * (3 - 2 * s))
            self.target = interpolate(self.target, goal, 1.0 - self.smoothing)
            q, dq = self.ik.solve(self.target, CONTROL_DT)
            self.steps_following += 1
            self.steps_at_speed_limit += bool(np.any(np.abs(dq) > 0.99 * self.ik.max_velocity))
        self.data.ctrl[:] = q + self.lead * dq
        mujoco.mj_step(self.model, self.data, self.substeps)
        mujoco.mj_forward(self.model, self.data)  # body poses for display match the new joints

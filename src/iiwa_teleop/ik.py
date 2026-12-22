"""Flange pose -> joint angles with differential IK (mink)."""

from __future__ import annotations

import mink
import mujoco
import numpy as np

from iiwa_teleop.scene import FLANGE_SITE, HOME, JOINTS

# LBR iiwa 14 R820 rated axis speeds, A1..A7
MAX_JOINT_VELOCITY = np.radians([85, 85, 100, 75, 130, 135, 135])


class ArmIK:
    """Tracks poses with the site ``frame`` (later: the TCP of a gripper)."""

    ITERATIONS = 2  # IK steps per update

    def __init__(self, model: mujoco.MjModel, frame: str = FLANGE_SITE, joint_speed: float = 1.0):
        """``joint_speed`` scales the real robot's axis speed limits."""
        self.max_velocity = joint_speed * MAX_JOINT_VELOCITY
        self.model = model
        self.frame = frame
        self.home = model.key(HOME).qpos.copy()
        self.configuration = mink.Configuration(model, self.home)
        self.frame_task = mink.FrameTask(frame, "site", position_cost=1.0, orientation_cost=0.3, lm_damping=1e-2)
        # Only settles the redundant elbow; weak enough not to pull the flange off its target.
        self.posture_task = mink.PostureTask(model, cost=1e-3)
        self.posture_task.set_target(self.home)
        self.limits = [
            mink.ConfigurationLimit(model),
            mink.VelocityLimit(model, dict(zip(JOINTS, self.max_velocity))),
            mink.CollisionAvoidanceLimit(
                model,
                [(self._geoms("link5", "link6", "link7"), self._geoms("world", "pedestal", "base", "link1", "link2"))],
                minimum_distance_from_collisions=0.02,
                collision_detection_distance=0.10,
            ),
        ]

    def _geoms(self, *bodies: str) -> list[int]:
        ids = {self.model.body(b).id for b in bodies}
        return [g for g in range(self.model.ngeom)
                if self.model.geom_bodyid[g] in ids and self.model.geom_contype[g]]

    @property
    def q(self) -> np.ndarray:
        return self.configuration.q.copy()

    def reset(self, q: np.ndarray | None = None) -> None:
        self.configuration.update(self.home if q is None else q)

    def pose(self) -> np.ndarray:
        """(4, 4) commanded pose of the tracked frame, in the robot base frame."""
        return self.configuration.get_transform_frame_to_world(self.frame, "site").as_matrix()

    def solve(self, target: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Move towards ``target`` for one control step. Returns joint positions and velocities."""
        q0 = self.q
        self.frame_task.set_target(mink.SE3.from_matrix(target))
        step = dt / self.ITERATIONS
        for _ in range(self.ITERATIONS):
            try:
                v = mink.solve_ik(self.configuration, [self.frame_task, self.posture_task], step, "daqp",
                                  damping=1e-4, limits=self.limits)
            except mink.NoSolutionFound:  # limits contradict each other: stand still
                break
            self.configuration.integrate_inplace(v, step)
        return self.q, (self.q - q0) / dt

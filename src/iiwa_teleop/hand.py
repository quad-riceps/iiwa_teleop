"""Vision Pro hand tracking -> target pose for the robot flange, at the index fingertip.

avp_stream conventions: ``<side>_wrist`` is a (1, 4, 4) pose in the AVP world (z up, metres),
``<side>_fingers`` are (25, 4, 4) joint poses in that wrist frame. Only joint positions are used,
so visionOS joint-axis conventions don't matter.
"""

from __future__ import annotations

import numpy as np

INDEX_KNUCKLE, INDEX_BASE, INDEX_TIP = 6, 7, 9  # indexKnuckle, indexIntermediateBase, indexTip
LITTLE_KNUCKLE = 21


def fingertip_pose(points: np.ndarray, side: str = "right") -> np.ndarray | None:
    """(4, 4) flange target from (25, 3) hand joint positions, in the frame of ``points``.

    origin: index fingertip
    z:      index finger pointing direction (the flange z axis points out of the robot)
    y:      to the user's right with the palm down, i.e. away from the thumb side of the palm for
            the right hand and towards it for the left hand. Taken from the knuckles, not the
            thumb, so pinching doesn't turn the flange. For a robot that faces the user this
            keeps joint 7 near its middle; y to the left would put it at its limit.
    """
    z = points[INDEX_TIP] - points[INDEX_BASE]
    y = points[LITTLE_KNUCKLE] - points[INDEX_KNUCKLE]
    if side == "left":
        y = -y
    if np.linalg.norm(z) < 1e-3 or np.linalg.norm(y) < 1e-3:
        return None
    z = z / np.linalg.norm(z)
    y = y / np.linalg.norm(y)
    y = y - (y @ z) * z
    if np.linalg.norm(y) < 0.1:  # finger parallel to the knuckle line: roll undefined
        return None
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = points[INDEX_TIP]
    return T


def hand_points(data, side: str = "right") -> np.ndarray | None:
    """(25, 3) joint positions in the AVP world from ``VisionProStreamer.get_latest()``.

    None if the hand isn't tracked.
    """
    if data is None:
        return None
    wrist = np.asarray(data[f"{side}_wrist"], float).reshape(-1, 4, 4)[0]
    local = np.asarray(data[f"{side}_fingers"], float).reshape(-1, 4, 4)[:25, :3, 3]
    if len(local) < 25 or not (np.isfinite(wrist).all() and np.isfinite(local).all()):
        return None
    if abs(np.linalg.det(wrist[:3, :3]) - 1.0) > 0.05 or np.linalg.norm(wrist[:3, 3]) < 1e-6:
        return None
    if np.ptp(local, axis=0).max() < 0.02:  # untracked hands have all joints at the origin
        return None
    return local @ wrist[:3, :3].T + wrist[:3, 3]


class HandReader:
    """Fingertip poses from a streamer. ``get_latest()`` keeps returning the last sample when
    tracking or the connection stops, so a hand that doesn't change for ``timeout`` s counts as
    lost (a real hand always jitters a little).

    The head pose comes in the same messages. If it freezes together with the hand, no messages
    arrive (network); if it keeps moving, the headset doesn't see the hand.
    """

    NETWORK = "no data from the headset"
    UNSEEN = "headset doesn't see the hand"
    GAP = 0.05  # [s] pauses longer than this are recorded

    def __init__(self, streamer, side: str = "right", timeout: float = 0.3):
        self.streamer, self.side, self.timeout = streamer, side, timeout
        self.intervals: list[float] = []  # [s] between new hand samples, for the lag report
        self.gaps: list[tuple[str, float]] = []  # (cause, duration [s])
        self._points: np.ndarray | None = None
        self._head: np.ndarray | None = None
        self._t_hand = 0.0
        self._head_updates = 0  # since the last new hand sample

    @property
    def cause(self) -> str:
        """Why the hand is currently missing."""
        # One update can slip in between the last hand sample and a network stall.
        return self.UNSEEN if self._head_updates > 1 else self.NETWORK

    def __call__(self, now: float) -> np.ndarray | None:
        data = self.streamer.get_latest()
        points = hand_points(data, self.side)
        new_hand = points is not None and (self._points is None or not np.array_equal(points, self._points))
        if new_hand:
            if self._points is not None:
                interval = now - self._t_hand
                self.intervals.append(interval)
                if interval > self.GAP:
                    self.gaps.append((self.cause, interval))
            self._points, self._t_hand = points, now
            self._head_updates = 0
        if data is not None:
            head = np.array(data["head"], float)
            if self._head is None or not np.array_equal(head, self._head):
                self._head = head
                self._head_updates += not new_hand
        if points is None or now - self._t_hand > self.timeout:
            return None
        return fingertip_pose(points, self.side)

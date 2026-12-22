import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from iiwa_teleop.hand import INDEX_TIP, HandReader, fingertip_pose, hand_points
from iiwa_teleop.ik import MAX_JOINT_VELOCITY, ArmIK
from iiwa_teleop.scene import load_model
from iiwa_teleop.synthetic import SyntheticHand, pointing_hand
from iiwa_teleop.teleop import CONTROL_DT, Teleop, place_in_front, placement

PLACE = placement(0.0, 1.0, 0.9, -90)


def error(A, B):
    """Position [m] and rotation [deg] difference."""
    rot = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()
    return np.linalg.norm(A[:3, 3] - B[:3, 3]), np.degrees(rot)


def tracking_sample(side="right", position=(0.3, 0.4, 1.1)):
    """What avp_stream returns, with the wrist in some rotated frame."""
    wrist = np.eye(4)
    wrist[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.5, 1.2]).as_matrix()
    wrist[:3, 3] = [0.2, 0.3, 1.0]
    world = pointing_hand(side) + position
    fingers = np.tile(np.eye(4), (25, 1, 1))
    fingers[:, :3, 3] = (world - wrist[:3, 3]) @ wrist[:3, :3]
    return {"head": np.eye(4)[None], f"{side}_wrist": wrist[None], f"{side}_fingers": fingers}, world


@pytest.mark.parametrize("side", ["right", "left"])
def test_target_is_at_the_fingertip(side):
    data, world = tracking_sample(side)
    points = hand_points(data, side)
    np.testing.assert_allclose(points, world, atol=1e-12)
    T = fingertip_pose(points, side)
    np.testing.assert_allclose(T[:3, 3], world[INDEX_TIP])
    # pointing along +x with the palm down: z forward, y right, x up, for both hands
    np.testing.assert_allclose(T[:3, :3], [[0, 0, 1], [0, -1, 0], [1, 0, 0]], atol=0.1)
    np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1)


def test_untracked_hand():
    data = {"right_wrist": np.eye(4)[None], "right_fingers": np.tile(np.eye(4), (25, 1, 1))}
    assert hand_points(None) is None
    assert hand_points(data) is None


def test_frozen_stream_counts_as_lost():
    class Streamer:
        def get_latest(self):
            return self.data

    streamer = Streamer()
    streamer.data = tracking_sample()[0]
    read = HandReader(streamer, timeout=0.3)
    assert read(0.0) is not None
    assert read(0.2) is not None
    assert read(0.5) is None
    streamer.data = tracking_sample(position=(0.31, 0.4, 1.1))[0]
    assert read(0.6) is not None


@pytest.mark.parametrize("head_moves", [True, False])
def test_cause_of_a_gap(head_moves):
    class Streamer:
        def get_latest(self):
            return self.data

    streamer = Streamer()
    read = HandReader(streamer)
    for i in range(100):  # 1 s at 100 Hz; the hand freezes from 0.2 to 0.7 s
        t = i * 0.01
        gap = 0.2 <= t < 0.7
        streamer.data = tracking_sample(position=(0.3, 0.4, 1.1 + (0.2 if gap else t) * 0.01))[0]
        streamer.data["head"][0, 0, 3] = 0.2 if gap and not head_moves else t
        read(t)
    [(cause, duration)] = read.gaps
    assert cause == (read.UNSEEN if head_moves else read.NETWORK)
    assert duration == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("offset, tilt, engages", [
    ([0.03, 0, 0], 20, True), ([0.08, 0, 0], 0, False), ([0, 0, 0], 45, False)])
def test_engages_only_at_the_flange(offset, tilt, engages):
    teleop = Teleop(PLACE)
    home = teleop.flange_pose()
    fingertip = PLACE @ home
    fingertip[:3, 3] += offset
    fingertip[:3, :3] = fingertip[:3, :3] @ Rotation.from_euler("x", tilt, degrees=True).as_matrix()
    for _ in range(100):
        teleop.step(fingertip)
    assert teleop.tracking == engages
    if engages:
        assert error(PLACE @ teleop.flange_pose(), fingertip)[0] < 2e-3
    else:
        assert error(teleop.flange_pose(), home)[0] < 1e-3


def test_placement():
    # the robot stands 1 m ahead (+y) and faces back to the origin
    fingertip = np.eye(4)
    fingertip[:3, 3] = [0.1, 0.5, 1.2]
    np.testing.assert_allclose((np.linalg.inv(PLACE) @ fingertip)[:3, 3], [0.5, 0.1, 0.3], atol=1e-12)


@pytest.mark.parametrize("yaw", [0, 90, 179, -120])
@pytest.mark.parametrize("look_down", [0, 60])
def test_robot_is_placed_in_front_facing_the_user(yaw, look_down):
    user = placement(1.0, -2.0, 1.6, yaw)  # x forward
    head = user.copy()  # avp_stream: x right, y forward, z up
    head[:3, :3] = user[:3, :3] @ Rotation.from_euler("zx", [-90, 0], degrees=True).as_matrix()
    head[:3, :3] = head[:3, :3] @ Rotation.from_euler("x", -look_down, degrees=True).as_matrix()
    base = placement(*place_in_front(head))
    seen = np.linalg.inv(user) @ base
    np.testing.assert_allclose(seen[:3, 3], [0.95, 0, -0.65], atol=1e-6)
    np.testing.assert_allclose(seen[:3, 0], [-1, 0, 0], atol=1e-6)  # robot faces the user
    flange = np.linalg.inv(user) @ base @ Teleop(base).flange_pose()
    np.testing.assert_allclose(flange[:3, 3], [0.45, 0, -0.45], atol=1e-3)
    np.testing.assert_allclose(flange[:3, 2], [0.707, 0, -0.707], atol=1e-3)  # away from the user, down


def random_reachable_poses(n):
    rng = np.random.default_rng(0)
    ik = ArmIK(load_model())
    lo, hi = ik.model.jnt_range.T
    for _ in range(n):
        ik.reset(np.clip(ik.home + rng.uniform(-0.5, 0.5, 7), lo + 0.05, hi - 0.05))
        yield ik.pose()


def test_ik_reaches_poses_within_limits():
    ik = ArmIK(load_model())
    lo, hi = ik.model.jnt_range.T
    for target in random_reachable_poses(20):
        ik.reset()
        for _ in range(400):
            q, dq = ik.solve(target, CONTROL_DT)
            assert np.all(np.abs(dq) <= MAX_JOINT_VELOCITY * 1.001)  # QP solver tolerance
            assert np.all((q >= lo - 1e-6) & (q <= hi + 1e-6))
        pos, rot = error(ik.pose(), target)
        assert pos < 2e-3 and rot < 1.0


@pytest.mark.parametrize("position", [(2.0, 0.5, 1.0), (0.0, 0.0, 0.1), (0.5, 0.0, -1.0), (-0.6, 0.0, 0.3)])
def test_bad_targets_settle_without_collision(position):
    base = placement(0, 0, 0.9, 0)
    teleop = Teleop(base)
    target = base @ teleop.ik.pose()
    for _ in range(50):
        teleop.step(target)  # engage
    assert teleop.tracking
    target[:3, 3] = base[:3, 3] + position
    for i in range(1500):
        teleop.step(target)
        assert teleop.data.ncon == 0, f"contact at step {i}"
    assert np.abs(teleop.data.qvel).max() < 0.05


def test_flange_follows_moving_fingertip():
    """The simulated flange, not just the IK solution, against the raw fingertip."""
    teleop = Teleop(PLACE)
    hand = SyntheticHand(PLACE)
    errors = []
    for i in range(1200):
        fingertip = hand(i * CONTROL_DT)
        teleop.step(fingertip)
        if i > 300:
            errors.append(error(PLACE @ teleop.flange_pose(), fingertip))
    pos, rot = np.max(errors, axis=0)
    print(f"max error {pos * 1000:.1f} mm, {rot:.2f} deg")
    assert pos < 2e-3 and rot < 1.0


def test_holds_when_tracking_is_lost_until_back_at_the_flange():
    teleop = Teleop(PLACE)
    hand = SyntheticHand(PLACE)
    for i in range(400):
        teleop.step(hand(i * CONTROL_DT))
    q = teleop.ik.q
    for _ in range(100):
        teleop.step(None)
    np.testing.assert_allclose(teleop.ik.q, q)
    np.testing.assert_allclose(teleop.data.qpos, q, atol=2e-3)
    before = teleop.flange_pose()
    for _ in range(100):
        teleop.step(hand(6.0))  # the hand comes back somewhere else: keep holding
    assert not teleop.tracking
    assert error(teleop.flange_pose(), before)[0] < 1e-3
    for _ in range(100):
        teleop.step(hand(4.0))  # back at the flange
    assert teleop.tracking
    assert error(PLACE @ teleop.flange_pose(), hand(4.0))[0] < 2e-3

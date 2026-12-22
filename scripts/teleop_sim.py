"""Teleoperate a simulated KUKA iiwa 14: its flange follows your index fingertip.

    uv run scripts/teleop_sim.py --ip <AVP_IP>             # Vision Pro (Tracking Streamer app)
    uv run scripts/teleop_sim.py --ip <AVP_IP> --viewer    # + MuJoCo viewer on this machine
    uv run scripts/teleop_sim.py --viewer                  # synthetic hand, no headset

Viewer keys: Space pause/resume, Backspace reset.
"""

import argparse
import queue
import time

import mujoco
import mujoco.viewer
import numpy as np

from iiwa_teleop.hand import HandReader
from iiwa_teleop.scene import SCENE_XML
from iiwa_teleop.synthetic import SyntheticHand
from iiwa_teleop.teleop import CONTROL_DT, Teleop, place_in_front, placement

VIEW_DT = 1 / 60
MAX_LAG = 0.05  # [s] further behind than this, the loop skips ahead instead of lagging
KEY_SPACE, KEY_BACKSPACE = 32, 259


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", help="Vision Pro IP address. Without it: a synthetic hand")
    parser.add_argument("--hand", choices=["right", "left"], default="right")
    parser.add_argument("--place", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW_DEG"),
                        help="fixed robot base in the AVP world, z up from the floor [m] "
                             "(default: automatic, in front of you). The robot should face you")
    parser.add_argument("--smoothing", type=float, default=0.2, help="target low-pass, 0 = off, ->1 = slow")
    parser.add_argument("--joint-speed", type=float, default=1.0,
                        help="factor on the real iiwa's joint speed limits; > 1 follows fast motions more closely, "
                             "but faster than the real robot can (default: %(default)s)")
    parser.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer on this machine")
    parser.add_argument("--duration", type=float, help="stop after this many seconds")
    args = parser.parse_args()
    if not 0.0 <= args.smoothing < 1.0:
        parser.error("--smoothing must be in [0, 1)")
    if args.joint_speed <= 0:
        parser.error("--joint-speed must be > 0")
    return args


def place_robot(streamer, delay: float = 3.0) -> list[float]:
    print(f"Look to where the robot should stand. It is placed in front of you in {delay:.0f} s ...")
    time.sleep(delay)
    place = place_in_front(np.asarray(streamer.get_latest()["head"], float).reshape(-1, 4, 4)[0])
    print("Robot placed: --place {:.2f} {:.2f} {:.2f} {:.0f}".format(*place))
    return place


def print_lag_report(teleop: Teleop, reader: HandReader | None, skipped: float) -> None:
    print("\nLag report")
    print(f"  control loop:    {skipped * 1000:.0f} ms skipped because this PC was too slow")
    if teleop.steps_following:
        share = 100 * teleop.steps_at_speed_limit / teleop.steps_following
        print(f"  joint speeds:    at their limit {share:.0f}% of the time (then the arm trails; see --joint-speed)")
    if reader is not None and reader.intervals:
        print(f"  tracking data:   every {1000 * np.median(reader.intervals):.0f} ms")
        for cause in (reader.NETWORK, reader.UNSEEN):
            ms = [1000 * duration for c, duration in reader.gaps if c == cause]
            print(f"  gaps over {1000 * reader.GAP:.0f} ms: {len(ms)}x {cause}"
                  + (f", longest {max(ms):.0f} ms, {sum(ms) / 1000:.1f} s in total" if ms else ""))


def draw_target(scene: mujoco.MjvScene, target: np.ndarray | None) -> None:
    """Target frame: x red, y green, z blue."""
    scene.ngeom = 0
    if target is None:
        return
    for axis in range(3):
        rgba = np.array([0.0, 0.0, 0.0, 1.0])
        rgba[axis] = 1.0
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.006, target[:3, 3],
                             target[:3, 3] + 0.12 * target[:3, axis])
        scene.ngeom += 1


def main() -> None:
    args = parse_args()
    streamer = None
    if args.ip:
        from avp_stream import VisionProStreamer

        streamer = VisionProStreamer(ip=args.ip, record=False)
        place = args.place or place_robot(streamer)
    else:
        place = args.place or [0.0, 1.0, 0.9, -90.0]
        read_fingertip = SyntheticHand(placement(*place), args.hand)
        print("No --ip: using a synthetic hand" + ("" if args.viewer else " (add --viewer to see the robot)"))
    teleop = Teleop(placement(*place), smoothing=args.smoothing, joint_speed=args.joint_speed)

    if streamer is not None:
        # force_reload: the USDZ cache only looks at scene_teleop.xml, not at the included iiwa14.xml
        streamer.configure_mujoco(str(SCENE_XML), teleop.model, teleop.data, relative_to=place,
                                  force_reload=True, streaming_hz=90)
        # configure_mujoco() switches the hand poses to the scene frame. Teleop converts them itself.
        streamer.set_origin("avp")
        streamer.start_webrtc()
        read_fingertip = HandReader(streamer, args.hand)
        print(f"To start, put your {args.hand} index fingertip on the flange, pointing the way the flange points, "
              "palm down.")

    keys: queue.Queue[int] = queue.Queue()
    viewer = None
    if args.viewer:
        viewer = mujoco.viewer.launch_passive(teleop.model, teleop.data, key_callback=keys.put)

    start = time.perf_counter()
    t = last_view = last_hint = skipped = 0.0
    was_tracking = False
    try:
        while viewer is None or viewer.is_running():
            wall = time.perf_counter() - start
            if args.duration is not None and wall > args.duration:
                break
            if wall < t:
                time.sleep(min(t - wall, 0.002))
                continue
            if wall - t > MAX_LAG:
                skipped += wall - t
                t = wall

            while not keys.empty():
                key = keys.get()
                if key == KEY_SPACE:
                    teleop.toggle_pause()
                    print("paused" if teleop.paused else "resumed")
                elif key == KEY_BACKSPACE:
                    teleop.reset()

            teleop.step(read_fingertip(t))
            t += CONTROL_DT
            if streamer is not None:
                streamer.update_sim()
            if teleop.tracking != was_tracking:
                was_tracking = teleop.tracking
                if was_tracking:
                    message = "following the hand"
                elif teleop.paused:
                    message = "holding still: paused"
                else:
                    message = f"holding still: {getattr(read_fingertip, 'cause', 'reset')}"
                print(f"[{t:6.1f}s] {message}")
            if teleop.offset is not None and not teleop.tracking and t - last_hint >= 1.0:
                distance, angle = teleop.offset
                print(f"[{t:6.1f}s] waiting: fingertip {100 * distance:.0f} cm and {np.degrees(angle):.0f} deg from the "
                      f"flange (needs {100 * teleop.ENGAGE_DISTANCE:.0f} cm, {np.degrees(teleop.ENGAGE_ANGLE):.0f} deg)")
                last_hint = t
            if viewer is not None and wall - last_view >= VIEW_DT:
                draw_target(viewer.user_scn, teleop.target)
                viewer.sync()
                last_view = wall
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
        print_lag_report(teleop, read_fingertip if streamer is not None else None, skipped)


if __name__ == "__main__":
    main()

# iiwa_teleop
Apple Vision Pro teleoperation of a KUKA LBR iiwa 14 in MuJoCo. The robot's **flange** follows your **index fingertip**; the IK uses [`mink`](https://github.com/kevinzakka/mink). Simulation only, no gripper yet.

## Setup
```bash
uv sync
```
Install **Tracking Streamer** from the App Store on the Vision Pro. PC and headset must be on the same network.

## Run
```bash
uv run scripts/teleop_sim.py --ip <AVP_IP>             # Vision Pro; the app shows the IP
uv run scripts/teleop_sim.py --ip <AVP_IP> --viewer    # + MuJoCo viewer on this machine
uv run scripts/teleop_sim.py --viewer                  # synthetic hand, no headset
uv run pytest                                          # checks without a headset
```

1. Start Tracking Streamer, then the script.
2. Look to where the robot should stand. After 3 s it is placed in front of you, facing you, and appears in the headset a few seconds later.
3. Put your right index fingertip on the flange, pointing the way the flange points (45° down, towards the robot), palm down. Within 5 cm and 30° the robot engages and follows. Until then it holds still, and the terminal shows how far off you are.
4. If the robot is covered by your hand, turn off *Visualizations → Hands Over AR* in Tracking Streamer.

When tracking is lost for more than 0.3 s the arm holds still. Put your fingertip back on the flange to continue.
With `--viewer`, in the MuJoCo window: **Space** pauses/resumes, **Backspace** resets.

| Option | Meaning |
|---|---|
| `--hand left` | use the left hand |
| `--place X Y Z YAW` | fixed robot base in the headset's world instead of in front of you: z up from the floor [m], yaw [deg]. The script prints the values of an automatic placement, for reuse |
| `--smoothing S` | target low-pass, 0 = off, towards 1 = slow. Default 0.2 |
| `--joint-speed F` | factor on the real iiwa's joint speed limits. Default 1; higher follows fast motions more closely, but faster than the real robot can |
| `--viewer` | open the MuJoCo viewer on this machine |

### Lag
Stopping the script prints a lag report:
* **joint speeds at their limit:** your hand is faster than a real iiwa (from roughly 0.3 m/s, or when turning the hand quickly). Move slower, or use `--joint-speed 3` in the sim.
* **gaps, headset doesn't see the hand:** it was out of view or covered, e.g. fingers hidden behind the hand. Keep it in front of you.
* **gaps, no data from the headset:** the network stalled. Use 5 GHz Wi-Fi, ideally with the PC on a cable.
* **control loop skipped:** the PC is too slow. Plug it in and use the Performance power mode.

## How it works
* **Target** (`src/iiwa_teleop/hand.py`): origin at the index fingertip, z along the index finger, y across the knuckles. With the palm down, y points to your right for both hands. The thumb isn't used, so pinching doesn't turn the flange.
* **IK** (`ik.py`): tracks the target within joint, speed (iiwa 14 R820 axis speeds) and collision limits. A weak pull towards the home pose settles the redundant elbow.
* **Loop** (`teleop.py`): 100 Hz; placement, engaging, smoothing, position servos with velocity feedforward.
* **Scene** (`scene.py`, `assets/kuka_iiwa_14/scene_teleop.xml`): the robot model is an unmodified copy from [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), under its own `LICENSE`.

The flange can't reach everywhere. Because the robot faces you, its wrist has to fold back when you point at it: pointing down or sideways is easy, pointing straight at the robot or upwards while far from it is not (joint 6 limit). Close to the base the elbow reaches its limit. The flange then goes as close as it can.

For a gripper, attach it at `attachment_site` and pass the name of its TCP site to `ArmIK`.

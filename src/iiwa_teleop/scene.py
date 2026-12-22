"""The MuJoCo teleop scene. World frame = robot base frame."""

from pathlib import Path

import mujoco

SCENE_XML = Path(__file__).resolve().parents[2] / "assets" / "kuka_iiwa_14" / "scene_teleop.xml"
FLANGE_SITE = "attachment_site"
JOINTS = tuple(f"joint{i}" for i in range(1, 8))
HOME = "teleop_home"


def load_model(base_height: float = 0.9) -> mujoco.MjModel:
    """The scene that is streamed to the headset, plus a floor and gravity compensation (the real
    iiwa's controller compensates gravity too). ``base_height``: robot base above the floor [m]."""
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05],
                            pos=[0, 0, -base_height], rgba=[0.45, 0.5, 0.55, 1])
    return spec.compile()

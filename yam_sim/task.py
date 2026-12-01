"""Task specification and success evaluation for YAM pick-and-place."""

import mujoco
import numpy as np

TASK_DESCRIPTION = "Pick up the red cube and put it on the green disk"


def cube_to_target_distance(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Horizontal distance in metres from the cube center to the target disk center."""
    cube_xy = data.body("cube").xpos[:2]
    disk_xy = model.geom("target").pos[:2]
    return float(np.linalg.norm(cube_xy - disk_xy))


def is_episode_successful(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """Return True if the cube rests on the floor with its center inside the target disk."""
    disk_radius = float(model.geom("target").size[0])
    floor_z = float(model.geom("floor").pos[2])
    cube_half_height = float(model.geom("cube").size[2])
    cube_z = float(data.body("cube").xpos[2])

    on_disk = cube_to_target_distance(model, data) < disk_radius
    resting_on_floor = cube_z < floor_z + 1.5 * cube_half_height
    return on_disk and resting_on_floor

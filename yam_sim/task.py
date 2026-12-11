"""Task specifications, geometry helpers, and success evaluation for yam_sim."""

from typing import Literal

import mujoco
import numpy as np

TaskName = Literal["pick_cube", "stack_cubes", "stack_cubes_3"]

SUPPORTED_TASKS: tuple[TaskName, ...] = ("pick_cube", "stack_cubes", "stack_cubes_3")

TASK_DESCRIPTIONS: dict[str, str] = {
    "pick_cube": "Pick up the red cube and put it on the green disk",
    "stack_cubes": "Pick up the red cube and stack it on top of the blue cube",
    "stack_cubes_3": "Stack the red cube on the blue cube, then stack the yellow cube on the red cube",
}

TASK_SCENE_FILES: dict[str, str] = {
    "pick_cube": "pick_cube.xml",
    "stack_cubes": "stack_cubes.xml",
    "stack_cubes_3": "stack_cubes_3.xml",
}

TASK_CUBE_BODIES: dict[str, tuple[str, ...]] = {
    "pick_cube": ("cube",),
    "stack_cubes": ("cube_red", "cube_blue"),
    "stack_cubes_3": ("cube_red", "cube_blue", "cube_yellow"),
}

# Backwards-compatible default description for the pick_cube baseline.
TASK_DESCRIPTION = TASK_DESCRIPTIONS["pick_cube"]

# Maximum horizontal center-to-center misalignment (metres) for a valid 4 cm cube stack.
STACK_MAX_XY_ERROR_M = 0.022


def validate_task_name(task_name: str) -> TaskName:
    """Validate that `task_name` is a supported yam_sim task."""
    if task_name not in TASK_DESCRIPTIONS:
        supported = ", ".join(SUPPORTED_TASKS)
        raise ValueError(f"Unsupported task_name {task_name!r}. Choose from: {supported}.")
    return task_name  # type: ignore[return-value]


def default_task_description(task_name: str) -> str:
    """Return the canonical language instruction for `task_name`."""
    return TASK_DESCRIPTIONS[validate_task_name(task_name)]


def body_yaw(data: mujoco.MjData, body_name: str) -> float:
    """Extract a body's world Z-axis yaw angle in radians from its rotation matrix."""
    rot = data.body(body_name).xmat.reshape(3, 3)
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def fold_cube_yaw(yaw: float) -> float:
    """Fold yaw into [-pi/4, pi/4] exploiting 90-degree square cube symmetry."""
    half_pi = np.pi / 2.0
    return float((yaw + np.pi / 4.0) % half_pi - np.pi / 4.0)


def yaw_alignment_error_deg(yaw_a: float, yaw_b: float) -> float:
    """Return minimal angular misalignment modulo 90 degrees, in [0.0, 45.0] deg."""
    diff = abs(fold_cube_yaw(yaw_a - yaw_b))
    return float(np.degrees(diff))


def cube_to_target_distance(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Horizontal distance in metres from the cube center to the target disk center."""
    cube_xy = data.body("cube").xpos[:2]
    disk_xy = model.geom("target").pos[:2]
    return float(np.linalg.norm(cube_xy - disk_xy))


def body_xy_distance(data: mujoco.MjData, body_a: str, body_b: str) -> float:
    """Horizontal XY distance in metres between two bodies."""
    return float(np.linalg.norm(data.body(body_a).xpos[:2] - data.body(body_b).xpos[:2]))


def is_resting_on_floor(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> bool:
    """Return True if a cube body is resting on the floor plane."""
    floor_z = float(model.geom("floor").pos[2])
    half_h = float(model.geom(body_name).size[2])
    z = float(data.body(body_name).xpos[2])
    return z < floor_z + 1.5 * half_h


def is_stacked_on(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    top_body: str,
    bottom_body: str,
    max_xy_err: float = STACK_MAX_XY_ERROR_M,
) -> bool:
    """Return True if `top_body` rests stably on top of `bottom_body`."""
    xy_dist = body_xy_distance(data, top_body, bottom_body)
    if xy_dist >= max_xy_err:
        return False

    h_top = float(model.geom(top_body).size[2])
    h_bottom = float(model.geom(bottom_body).size[2])
    expected_dz = h_top + h_bottom
    dz = float(data.body(top_body).xpos[2] - data.body(bottom_body).xpos[2])
    return 0.85 * expected_dz <= dz <= 1.25 * expected_dz


def is_episode_successful(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    task_name: str = "pick_cube",
) -> bool:
    """Evaluate task success for `pick_cube`, `stack_cubes`, or `stack_cubes_3`."""
    validated = validate_task_name(task_name)
    if validated == "pick_cube":
        disk_radius = float(model.geom("target").size[0])
        on_disk = cube_to_target_distance(model, data) < disk_radius
        return on_disk and is_resting_on_floor(model, data, "cube")

    base_ok = is_resting_on_floor(model, data, "cube_blue")
    red_on_blue = is_stacked_on(model, data, "cube_red", "cube_blue")
    if validated == "stack_cubes":
        return base_ok and red_on_blue

    yellow_on_red = is_stacked_on(model, data, "cube_yellow", "cube_red")
    return base_ok and red_on_blue and yellow_on_red


def task_metrics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    task_name: str = "pick_cube",
) -> dict[str, float | bool | None]:
    """Return structured diagnostic metrics for the given task state."""
    validated = validate_task_name(task_name)
    if validated == "pick_cube":
        return {
            "primary_error_m": cube_to_target_distance(model, data),
            "top_cube_z_m": float(data.body("cube").xpos[2]),
            "yaw_error_deg": None,
        }

    red_blue_xy = body_xy_distance(data, "cube_red", "cube_blue")
    red_blue_yaw = yaw_alignment_error_deg(body_yaw(data, "cube_red"), body_yaw(data, "cube_blue"))
    if validated == "stack_cubes":
        return {
            "primary_error_m": red_blue_xy,
            "top_cube_z_m": float(data.body("cube_red").xpos[2]),
            "yaw_error_deg": red_blue_yaw,
        }

    yellow_red_xy = body_xy_distance(data, "cube_yellow", "cube_red")
    yellow_red_yaw = yaw_alignment_error_deg(
        body_yaw(data, "cube_yellow"), body_yaw(data, "cube_red")
    )
    return {
        "primary_error_m": max(red_blue_xy, yellow_red_xy),
        "top_cube_z_m": float(data.body("cube_yellow").xpos[2]),
        "yaw_error_deg": max(red_blue_yaw, yellow_red_yaw),
        "stage1_red_on_blue": is_stacked_on(model, data, "cube_red", "cube_blue"),
        "stage2_yellow_on_red": is_stacked_on(model, data, "cube_yellow", "cube_red"),
    }

"""Task specifications, geometry helpers, and success evaluation for yam_sim."""

from typing import Literal

import mujoco
import numpy as np

TaskName = Literal[
    "pick_cube",
    "stack_cubes",
    "stack_cubes_3",
    "stack_red_3",
    "adaptive_stack",
    "sort_stack",
]

SUPPORTED_TASKS: tuple[TaskName, ...] = (
    "pick_cube",
    "stack_cubes",
    "stack_cubes_3",
    "stack_red_3",
    "adaptive_stack",
    "sort_stack",
)

TASK_DESCRIPTIONS: dict[str, str] = {
    "pick_cube": "Pick up the red cube and put it on the green disk",
    "stack_cubes": "Pick up the red cube and stack it on top of the blue cube",
    "stack_cubes_3": "Stack the red cube on the blue cube, then stack the yellow cube on the red cube",
    "stack_red_3": "Stack all three red cubes into a tower on the red disk",
    "adaptive_stack": "Stack all red cubes into a tower on the red disk if present, otherwise stack them onto each other",
    "sort_stack": "Sort the red and green cubes and stack them into two towers on the matching colored disks",
}

TASK_SCENE_FILES: dict[str, str] = {
    "pick_cube": "pick_cube.xml",
    "stack_cubes": "stack_cubes.xml",
    "stack_cubes_3": "stack_cubes_3.xml",
    "stack_red_3": "stack_red_3.xml",
    "adaptive_stack": "adaptive_stack.xml",
    "sort_stack": "sort_stack.xml",
}

TASK_CUBE_BODIES: dict[str, tuple[str, ...]] = {
    "pick_cube": ("cube",),
    "stack_cubes": ("cube_red", "cube_blue"),
    "stack_cubes_3": ("cube_red", "cube_blue", "cube_yellow"),
    "stack_red_3": ("cube_red_1", "cube_red_2", "cube_red_3"),
    "adaptive_stack": ("cube_red_1", "cube_red_2", "cube_red_3"),
    "sort_stack": (
        "cube_red_1",
        "cube_red_2",
        "cube_red_3",
        "cube_green_1",
        "cube_green_2",
        "cube_green_3",
    ),
}

# sort_stack colour groups and their matching target disks (red tower first, then green).
SORT_STACK_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("target_red", ("cube_red_1", "cube_red_2", "cube_red_3")),
    ("target_green", ("cube_green_1", "cube_green_2", "cube_green_3")),
)

# Balanced (has_disk, num_cubes) modes for adaptive_stack.
ADAPTIVE_MODES: tuple[tuple[bool, int], ...] = (
    (True, 1),
    (True, 2),
    (True, 3),
    (False, 2),
    (False, 3),
)

# Cubes parked with x <= ACTIVE_CUBE_X_THRESHOLD are treated as inactive/hidden off-camera.
ACTIVE_CUBE_X_THRESHOLD = -0.5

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


def body_to_geom_xy_distance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    geom_name: str,
) -> float:
    """Horizontal XY distance in metres from `body_name` to static `geom_name`."""
    return float(np.linalg.norm(data.body(body_name).xpos[:2] - model.geom(geom_name).pos[:2]))


def tower_height_on_disk(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cube_bodies: tuple[str, ...],
    disk_geom_name: str,
) -> tuple[int, tuple[str, ...]]:
    """Compute permutation-invariant tower height on `disk_geom_name` (0..len(cube_bodies))."""
    ordered = tuple(sorted(cube_bodies, key=lambda name: float(data.body(name).xpos[2])))
    disk_radius = float(model.geom(disk_geom_name).size[0])
    bottom = ordered[0]
    if not (
        is_resting_on_floor(model, data, bottom)
        and body_to_geom_xy_distance(model, data, bottom, disk_geom_name) < disk_radius
    ):
        return 0, ordered

    height = 1
    for lower, upper in zip(ordered, ordered[1:], strict=False):
        if is_stacked_on(model, data, upper, lower):
            height += 1
        else:
            break
    return height, ordered


def disk_is_visible(model: mujoco.MjModel, disk_geom_name: str = "target_red") -> bool:
    """Return True if the optional target disk is currently shown on the table."""
    return bool(model.geom(disk_geom_name).rgba[3] > 0.5)


def active_cube_bodies(
    data: mujoco.MjData,
    cube_bodies: tuple[str, ...],
) -> tuple[str, ...]:
    """Return the subset of cube bodies currently placed in the active workspace."""
    return tuple(
        name for name in cube_bodies if float(data.body(name).xpos[0]) > ACTIVE_CUBE_X_THRESHOLD
    )


def adaptive_scenario_tag(model: mujoco.MjModel, data: mujoco.MjData) -> str:
    """Return a concise scenario tag like 'disk_n2' or 'nodisk_n3' for adaptive_stack."""
    prefix = "disk" if disk_is_visible(model) else "nodisk"
    count = len(active_cube_bodies(data, TASK_CUBE_BODIES["adaptive_stack"]))
    return f"{prefix}_n{count}"


def tower_height_free(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cube_bodies: tuple[str, ...],
) -> tuple[int, tuple[str, ...]]:
    """Compute permutation-invariant free-standing tower height (no target disk required)."""
    ordered = tuple(sorted(cube_bodies, key=lambda name: float(data.body(name).xpos[2])))
    if not ordered or not is_resting_on_floor(model, data, ordered[0]):
        return 0, ordered

    height = 1
    for lower, upper in zip(ordered, ordered[1:], strict=False):
        if is_stacked_on(model, data, upper, lower):
            height += 1
        else:
            break
    return height, ordered


def is_episode_successful(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    task_name: str = "pick_cube",
) -> bool:
    """Evaluate task success for any supported `yam_sim` task."""
    validated = validate_task_name(task_name)
    if validated == "pick_cube":
        disk_radius = float(model.geom("target").size[0])
        on_disk = cube_to_target_distance(model, data) < disk_radius
        return on_disk and is_resting_on_floor(model, data, "cube")

    if validated == "stack_red_3":
        height, _ = tower_height_on_disk(
            model, data, TASK_CUBE_BODIES["stack_red_3"], "target_red"
        )
        return height == 3

    if validated == "sort_stack":
        return all(
            tower_height_on_disk(model, data, cubes, disk)[0] == len(cubes)
            for disk, cubes in SORT_STACK_GROUPS
        )

    if validated == "adaptive_stack":
        active = active_cube_bodies(data, TASK_CUBE_BODIES["adaptive_stack"])
        if not active:
            return False
        if disk_is_visible(model):
            height, _ = tower_height_on_disk(model, data, active, "target_red")
        else:
            height, _ = tower_height_free(model, data, active)
        return height == len(active)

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
) -> dict[str, float | int | str | bool | None]:
    """Return structured diagnostic metrics for the given task state."""
    validated = validate_task_name(task_name)
    if validated == "pick_cube":
        return {
            "primary_error_m": cube_to_target_distance(model, data),
            "top_cube_z_m": float(data.body("cube").xpos[2]),
            "yaw_error_deg": None,
            "tower_height": None,
            "target_height": None,
            "scenario_tag": None,
        }

    if validated == "sort_stack":
        heights: list[int] = []
        errors: list[float] = []
        yaw_errors: list[float] = []
        top_z = 0.0
        for disk, cubes in SORT_STACK_GROUPS:
            height, ordered = tower_height_on_disk(model, data, cubes, disk)
            heights.append(height)
            errors.append(body_to_geom_xy_distance(model, data, ordered[0], disk))
            errors.extend(
                body_xy_distance(data, upper, lower)
                for lower, upper in zip(ordered, ordered[1:], strict=False)
            )
            yaw_errors.extend(
                yaw_alignment_error_deg(body_yaw(data, upper), body_yaw(data, lower))
                for lower, upper in zip(ordered, ordered[1:], strict=False)
            )
            top_z = max(top_z, float(data.body(ordered[-1]).xpos[2]))
        red_h, green_h = heights
        return {
            "primary_error_m": max(errors),
            "top_cube_z_m": top_z,
            "yaw_error_deg": max(yaw_errors),
            "tower_height": red_h + green_h,
            "target_height": sum(len(cubes) for _, cubes in SORT_STACK_GROUPS),
            "scenario_tag": None,
            "red_tower_height": red_h,
            "green_tower_height": green_h,
        }

    if validated == "adaptive_stack":
        active = active_cube_bodies(data, TASK_CUBE_BODIES["adaptive_stack"])
        has_disk = disk_is_visible(model)
        if has_disk:
            height, ordered = tower_height_on_disk(model, data, active, "target_red")
            errors = [body_to_geom_xy_distance(model, data, ordered[0], "target_red")]
            errors.extend(
                body_xy_distance(data, upper, lower)
                for lower, upper in zip(ordered, ordered[1:], strict=False)
            )
            yaw_err = max(yaw_alignment_error_deg(body_yaw(data, name), 0.0) for name in ordered)
        else:
            height, ordered = tower_height_free(model, data, active)
            errors = [
                body_xy_distance(data, upper, lower)
                for lower, upper in zip(ordered, ordered[1:], strict=False)
            ] or [0.0]
            yaw_err = max(
                (
                    yaw_alignment_error_deg(body_yaw(data, upper), body_yaw(data, lower))
                    for lower, upper in zip(ordered, ordered[1:], strict=False)
                ),
                default=0.0,
            )
        return {
            "primary_error_m": max(errors),
            "top_cube_z_m": float(data.body(ordered[-1]).xpos[2]),
            "yaw_error_deg": yaw_err,
            "tower_height": height,
            "target_height": len(active),
            "scenario_tag": adaptive_scenario_tag(model, data),
        }

    if validated == "stack_red_3":
        height, ordered = tower_height_on_disk(
            model, data, TASK_CUBE_BODIES["stack_red_3"], "target_red"
        )
        bottom, middle, top = ordered
        base_err = body_to_geom_xy_distance(model, data, bottom, "target_red")
        mid_err = body_xy_distance(data, middle, bottom)
        top_err = body_xy_distance(data, top, middle)
        yaw_err = max(
            yaw_alignment_error_deg(body_yaw(data, middle), body_yaw(data, bottom)),
            yaw_alignment_error_deg(body_yaw(data, top), body_yaw(data, middle)),
        )
        return {
            "primary_error_m": max(base_err, mid_err, top_err),
            "top_cube_z_m": float(data.body(top).xpos[2]),
            "yaw_error_deg": yaw_err,
            "tower_height": height,
            "target_height": 3,
            "scenario_tag": None,
        }

    red_blue_xy = body_xy_distance(data, "cube_red", "cube_blue")
    red_blue_yaw = yaw_alignment_error_deg(body_yaw(data, "cube_red"), body_yaw(data, "cube_blue"))
    if validated == "stack_cubes":
        return {
            "primary_error_m": red_blue_xy,
            "top_cube_z_m": float(data.body("cube_red").xpos[2]),
            "yaw_error_deg": red_blue_yaw,
            "tower_height": 2 if is_episode_successful(model, data, "stack_cubes") else 1,
            "target_height": 2,
            "scenario_tag": None,
        }

    yellow_red_xy = body_xy_distance(data, "cube_yellow", "cube_red")
    yellow_red_yaw = yaw_alignment_error_deg(
        body_yaw(data, "cube_yellow"), body_yaw(data, "cube_red")
    )
    stage1 = is_resting_on_floor(model, data, "cube_blue") and is_stacked_on(
        model, data, "cube_red", "cube_blue"
    )
    stage2 = stage1 and is_stacked_on(model, data, "cube_yellow", "cube_red")
    return {
        "primary_error_m": max(red_blue_xy, yellow_red_xy),
        "top_cube_z_m": float(data.body("cube_yellow").xpos[2]),
        "yaw_error_deg": max(red_blue_yaw, yellow_red_yaw),
        "tower_height": 3 if stage2 else (2 if stage1 else 1),
        "target_height": 3,
        "scenario_tag": None,
    }

"""Scripted 6-DoF differential IK expert for YAM tasks using mink."""

from dataclasses import dataclass

import mink
import mujoco
import numpy as np
from mink import SE3

from yam_sim.robot import (
    OBSERVED_JOINTS,
    convert_q_radians_to_scaled,
    q_start_array,
)
from yam_sim.task import body_yaw, fold_cube_yaw, validate_task_name

# Base top-down grasp orientation for YAM's grasp_site (world yaw = 0):
# +z along fingertips -> -z world (straight down)
# +y along finger rail -> +y world
# +x -> -x world (keeps wrist_cam facing cleanly down toward the workspace)
BASE_GRIPPER_ROT_MATRIX = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)
TARGET_GRIPPER_ROT = mink.SO3.from_matrix(BASE_GRIPPER_ROT_MATRIX)

DAMPING = 1e-3
IK_ITERATIONS = 100
GRIPPER_OPEN = 100.0
GRIPPER_CLOSED = 0.0

CUBE_HEIGHT_M = 0.04
GRASP_Z_FLOOR_M = 0.012
PLACE_CLEARANCE_M = 0.004


def gripper_rotation_for_yaw(yaw_rad: float) -> mink.SO3:
    """Return top-down gripper SO3 rotated around world +Z by `fold_cube_yaw(yaw_rad)`."""
    phi = fold_cube_yaw(yaw_rad)
    c, s = float(np.cos(phi)), float(np.sin(phi))
    rot_z = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return mink.SO3.from_matrix(rot_z @ BASE_GRIPPER_ROT_MATRIX)


@dataclass(frozen=True)
class Waypoint:
    """Single waypoint along an expert trajectory."""

    name: str
    target_kind: str  # "body" | "disk" | "home"
    target_name: str
    target_z: float
    q_gripper: float
    duration: float
    align_yaw: bool = False


PICK_CUBE_WAYPOINTS: tuple[Waypoint, ...] = (
    Waypoint("above_cube", "body", "cube", 0.11, GRIPPER_OPEN, 1.5),
    Waypoint("descend", "body", "cube", GRASP_Z_FLOOR_M, GRIPPER_OPEN, 0.9),
    Waypoint("close", "body", "cube", GRASP_Z_FLOOR_M, GRIPPER_CLOSED, 0.5),
    Waypoint("hold", "body", "cube", GRASP_Z_FLOOR_M, GRIPPER_CLOSED, 0.2),
    Waypoint("lift", "body", "cube", 0.11, GRIPPER_CLOSED, 0.9),
    Waypoint("carry", "disk", "target", 0.11, GRIPPER_CLOSED, 1.3),
    Waypoint("lower", "disk", "target", 0.020, GRIPPER_CLOSED, 0.9),
    Waypoint("open", "disk", "target", 0.020, GRIPPER_OPEN, 0.4),
    Waypoint("retreat", "disk", "target", 0.11, GRIPPER_OPEN, 0.7),
    Waypoint("home", "home", "", 0.0, GRIPPER_OPEN, 1.2),
    Waypoint("rest", "home", "", 0.0, GRIPPER_OPEN, 0.4),
)


def _stack_transfer_waypoints(
    src_body: str,
    dst_body: str,
    stack_level: int,
) -> tuple[Waypoint, ...]:
    """Build yaw-aligned pick-and-stack waypoints for placing `src_body` at `stack_level`."""
    place_z = GRASP_Z_FLOOR_M + stack_level * CUBE_HEIGHT_M + PLACE_CLEARANCE_M
    clearance_z = max(0.13, place_z + 0.075)
    tag = f"l{stack_level}_{src_body}"
    return (
        Waypoint(f"{tag}_above_src", "body", src_body, clearance_z, GRIPPER_OPEN, 1.3, align_yaw=True),
        Waypoint(f"{tag}_descend", "body", src_body, GRASP_Z_FLOOR_M, GRIPPER_OPEN, 0.9, align_yaw=True),
        Waypoint(f"{tag}_close", "body", src_body, GRASP_Z_FLOOR_M, GRIPPER_CLOSED, 0.5, align_yaw=True),
        Waypoint(f"{tag}_hold", "body", src_body, GRASP_Z_FLOOR_M, GRIPPER_CLOSED, 0.2, align_yaw=True),
        Waypoint(f"{tag}_lift", "body", src_body, clearance_z, GRIPPER_CLOSED, 0.9, align_yaw=True),
        Waypoint(f"{tag}_carry", "body", dst_body, clearance_z, GRIPPER_CLOSED, 1.4, align_yaw=True),
        Waypoint(f"{tag}_lower", "body", dst_body, place_z, GRIPPER_CLOSED, 1.0, align_yaw=True),
        Waypoint(f"{tag}_open", "body", dst_body, place_z, GRIPPER_OPEN, 0.45, align_yaw=True),
        Waypoint(f"{tag}_retreat", "body", dst_body, clearance_z, GRIPPER_OPEN, 0.8, align_yaw=True),
    )


def _waypoints_for_task(task_name: str) -> tuple[Waypoint, ...]:
    validated = validate_task_name(task_name)
    if validated == "pick_cube":
        return PICK_CUBE_WAYPOINTS

    tail = (
        Waypoint("home", "home", "", 0.0, GRIPPER_OPEN, 1.1),
        Waypoint("rest", "home", "", 0.0, GRIPPER_OPEN, 0.4),
    )
    stage1 = _stack_transfer_waypoints("cube_red", "cube_blue", stack_level=1)
    if validated == "stack_cubes":
        return (*stage1, *tail)

    stage2 = _stack_transfer_waypoints("cube_yellow", "cube_blue", stack_level=2)
    return (*stage1, *stage2, *tail)


class Expert:
    """Plans joint-space trajectories using 6-DoF differential IK (mink)."""

    def __init__(self, model: mujoco.MjModel, fps: int, task_name: str = "pick_cube"):
        self.model = model
        self.fps = fps
        self.task_name = validate_task_name(task_name)
        self.waypoints = _waypoints_for_task(self.task_name)

        self.mink_configuration = mink.Configuration(model)
        self.frame_task = mink.FrameTask(
            frame_name="grasp_site",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=0.5,
        )
        self.posture_task = mink.PostureTask(model, cost=1e-3)
        self.limits = [mink.ConfigurationLimit(model)]

        self.obs_qposadr = [int(model.joint(name).qposadr[0]) for name in OBSERVED_JOINTS]
        self.disk_xy = (
            model.geom("target").pos[:2].copy() if self.task_name == "pick_cube" else None
        )
        self.q_start = q_start_array()

    def _solve_diff_ik(self, target_pose: SE3) -> np.ndarray:
        """Solve differential IK for `grasp_site` and return normalized 7-DoF targets."""
        self.frame_task.set_target(target_pose)
        dt = 1.0
        for _ in range(IK_ITERATIONS):
            velocity = mink.solve_ik(
                self.mink_configuration,
                [self.frame_task, self.posture_task],
                dt,
                solver="daqp",
                damping=DAMPING,
                limits=self.limits,
            )
            self.mink_configuration.integrate_inplace(velocity, dt)

        q_rad = self.mink_configuration.q[self.obs_qposadr]
        return convert_q_radians_to_scaled(self.model, q_rad)

    def _calculate_target_pose(self, simulation_data: mujoco.MjData, waypoint: Waypoint) -> SE3:
        if waypoint.target_kind == "body":
            translation_xy = simulation_data.body(waypoint.target_name).xpos[:2]
            rotation = (
                gripper_rotation_for_yaw(body_yaw(simulation_data, waypoint.target_name))
                if waypoint.align_yaw
                else TARGET_GRIPPER_ROT
            )
        elif waypoint.target_kind == "disk":
            if self.disk_xy is None:
                raise ValueError("Disk target requested on a scene without a target disk.")
            translation_xy = self.disk_xy
            rotation = TARGET_GRIPPER_ROT
        else:
            raise ValueError(f"Unsupported waypoint target_kind for IK: {waypoint.target_kind}")

        translation = np.array(
            [translation_xy[0], translation_xy[1], waypoint.target_z], dtype=np.float64
        )
        return SE3.from_rotation_and_translation(rotation, translation)

    def _build_trajectory(
        self, q_current: np.ndarray, q_goal: np.ndarray, duration: float
    ) -> np.ndarray:
        frames_count = max(1, round(duration * self.fps))
        return np.linspace(q_current, q_goal, frames_count + 1)[1:]

    def _calculate_q_goal(
        self, waypoint: Waypoint, simulation_data: mujoco.MjData
    ) -> np.ndarray:
        if waypoint.target_kind == "home":
            q_goal = self.q_start.copy()
        else:
            target_pose = self._calculate_target_pose(simulation_data, waypoint)
            q_goal = self._solve_diff_ik(target_pose)
        q_goal[-1] = waypoint.q_gripper
        return q_goal

    def plan_trajectory(self, simulation_data: mujoco.MjData) -> np.ndarray:
        """Return normalized joint targets of shape (frames, 7) for one full episode."""
        self.mink_configuration.update(simulation_data.qpos)
        self.posture_task.set_target(simulation_data.qpos.copy())

        segments: list[np.ndarray] = []
        q_current = self.q_start.copy()
        for waypoint in self.waypoints:
            q_goal = self._calculate_q_goal(waypoint, simulation_data)
            segments.append(self._build_trajectory(q_current, q_goal, waypoint.duration))
            q_current = q_goal

        return np.concatenate(segments, axis=0)

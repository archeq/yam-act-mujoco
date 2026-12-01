"""Scripted IK expert for the YAM pick-and-place task using mink."""

from dataclasses import dataclass
from typing import Literal

import mink
import mujoco
import numpy as np
from mink import SE3

from yam_sim.robot import (
    OBSERVED_JOINTS,
    convert_q_radians_to_scaled,
    q_start_array,
)

# Top-down grasp orientation for YAM's grasp_site:
# +z along fingertips -> -z world (straight down)
# +y along finger rail -> +y world
# +x -> -x world (keeps wrist_cam facing cleanly down toward the workspace)
TARGET_GRIPPER_ROT = mink.SO3.from_matrix(
    np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
)

DAMPING = 1e-3
IK_ITERATIONS = 100
GRIPPER_OPEN = 100.0
GRIPPER_CLOSED = 0.0


@dataclass(frozen=True)
class Waypoint:
    """Single waypoint along the expert trajectory."""

    name: str
    target_xy: Literal["cube", "disk", "home"]
    target_z: float
    q_gripper: float
    duration: float


# Floor is at z = -0.01 m; a 4 cm cube has center z = +0.01 m.
# grasp_site is ~1 cm above the bottom edge of the finger pads, so target_z = 0.012 m
# grasps squarely around the cube center with > 1 cm floor clearance.
WAYPOINTS: tuple[Waypoint, ...] = (
    Waypoint("above_cube", target_xy="cube", target_z=0.11, q_gripper=GRIPPER_OPEN, duration=1.5),
    Waypoint("descend", target_xy="cube", target_z=0.012, q_gripper=GRIPPER_OPEN, duration=0.9),
    Waypoint("close", target_xy="cube", target_z=0.012, q_gripper=GRIPPER_CLOSED, duration=0.5),
    Waypoint("hold", target_xy="cube", target_z=0.012, q_gripper=GRIPPER_CLOSED, duration=0.2),
    Waypoint("lift", target_xy="cube", target_z=0.11, q_gripper=GRIPPER_CLOSED, duration=0.9),
    Waypoint("carry", target_xy="disk", target_z=0.11, q_gripper=GRIPPER_CLOSED, duration=1.3),
    Waypoint("lower", target_xy="disk", target_z=0.020, q_gripper=GRIPPER_CLOSED, duration=0.9),
    Waypoint("open", target_xy="disk", target_z=0.020, q_gripper=GRIPPER_OPEN, duration=0.4),
    Waypoint("retreat", target_xy="disk", target_z=0.11, q_gripper=GRIPPER_OPEN, duration=0.7),
    Waypoint("home", target_xy="home", target_z=0.0, q_gripper=GRIPPER_OPEN, duration=1.2),
    Waypoint("rest", target_xy="home", target_z=0.0, q_gripper=GRIPPER_OPEN, duration=0.4),
)


class Expert:
    """Plans joint-space pick-and-place trajectories using differential IK."""

    def __init__(self, model: mujoco.MjModel, fps: int):
        self.model = model
        self.fps = fps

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
        self.disk_xy = model.geom("target").pos[:2].copy()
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
        if waypoint.target_xy == "cube":
            translation_xy = simulation_data.body("cube").xpos[:2]
        elif waypoint.target_xy == "disk":
            translation_xy = self.disk_xy
        else:
            raise ValueError(f"Unsupported waypoint target_xy for IK: {waypoint.target_xy}")

        translation = np.array(
            [translation_xy[0], translation_xy[1], waypoint.target_z], dtype=np.float64
        )
        return SE3.from_rotation_and_translation(TARGET_GRIPPER_ROT, translation)

    def _build_trajectory(
        self, q_current: np.ndarray, q_goal: np.ndarray, duration: float
    ) -> np.ndarray:
        frames_count = max(1, round(duration * self.fps))
        return np.linspace(q_current, q_goal, frames_count + 1)[1:]

    def _calculate_q_goal(
        self, waypoint: Waypoint, simulation_data: mujoco.MjData
    ) -> np.ndarray:
        if waypoint.target_xy == "home":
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
        for waypoint in WAYPOINTS:
            q_goal = self._calculate_q_goal(waypoint, simulation_data)
            segments.append(self._build_trajectory(q_current, q_goal, waypoint.duration))
            q_current = q_goal

        return np.concatenate(segments, axis=0)

"""I2RT YAM (linear_4310 + wrist D405) simulation robot for LeRobot."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import mujoco
import numpy as np
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots import Robot, RobotConfig

from yam_sim.task import (
    ADAPTIVE_MODES,
    TASK_CUBE_BODIES,
    TASK_SCENE_FILES,
    validate_task_name,
)

# Six revolute arm joints plus the linear parallel gripper actuator.
# LeRobot represents arm joints in [-100, 100] and gripper in [0, 100].
ARM_JOINTS: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)
ACTUATORS: tuple[str, ...] = (*ARM_JOINTS, "gripper")

# MuJoCo joint names corresponding 1-to-1 with ACTUATORS.
# The linear_4310 gripper couples right_finger to left_finger via an equality constraint.
OBSERVED_JOINTS: tuple[str, ...] = (*ARM_JOINTS, "left_finger")
FINGER_JOINTS: tuple[str, str] = ("left_finger", "right_finger")

# Home pose in normalized units: arm hovering over the workspace with wrist_cam
# pointing down at both the cube spawn region and target area.
# Corresponds to approximately [0.0, 1.30, 1.65, -1.45, 0.0, 0.0] rad + open gripper.
Q_START: dict[str, float] = {
    "joint1": -9.09,
    "joint2": -29.06,
    "joint3": 5.04,
    "joint4": -85.11,
    "joint5": 0.0,
    "joint6": 0.0,
    "gripper": 100.0,
}

MENAGERIE_MODEL_DIR = Path(__file__).resolve().parents[1] / "assets/menagerie/i2rt_yam"
DEFAULT_SCENE = MENAGERIE_MODEL_DIR / TASK_SCENE_FILES["pick_cube"]

# Cube spawn rectangle in world XY (metres) for pick_cube (kept clear of disk at (0.26, -0.18)).
CUBE_POS_MIN = (0.26, -0.06)
CUBE_POS_MAX = (0.40, 0.12)

# Spawn rectangle and minimum separation (metres) for multi-cube stacking tasks.
STACK_POS_MIN = (0.24, -0.15)
STACK_POS_MAX = (0.39, 0.15)
# Spawn rectangle for stack_red_3 and adaptive_stack (when disk is visible at (0.26, -0.17)).
RED3_POS_MIN = (0.24, -0.05)
RED3_POS_MAX = (0.41, 0.16)
# Spawn rectangle for adaptive_stack when no disk is shown (full workspace).
ADAPTIVE_NODISK_POS_MIN = (0.24, -0.14)
ADAPTIVE_NODISK_POS_MAX = (0.40, 0.14)
# Spawn rectangle and minimum separation for sort_stack: 6 cubes between the red disk
# (0.26, -0.18) and the green disk (0.26, 0.18).
SORT_STACK_POS_MIN = (0.24, -0.11)
SORT_STACK_POS_MAX = (0.43, 0.11)
SORT_STACK_MIN_SEPARATION = 0.085
# Minimum XY distance from every cube to both disk centres. The open linear_4310 fingers
# reach ~7 cm sideways from grasp_site, so a cube picked closer than this to a disk would
# let the fingers hit a (partially) built tower on it.
SORT_STACK_DISK_CLEARANCE = 0.105
# Minimum anchor-distance gap between closest and 2nd-closest cube when no disk is shown.
MIN_BASE_TIE_MARGIN = 0.035
MIN_CUBE_SEPARATION = 0.095
DISK_VISIBLE_Z = -0.009
DISK_HIDDEN_Z = -1.0

# Weighted sampling probabilities for ADAPTIVE_MODES during dataset collection:
# (disk_n1, disk_n2, disk_n3, nodisk_n2, nodisk_n3) -> oversample hard 3-cube modes.
ADAPTIVE_MODE_WEIGHTS_WEIGHTED: tuple[float, ...] = (0.10, 0.15, 0.25, 0.15, 0.35)

# Controlled Out-Of-Distribution (OOD) evaluation presets outside the training DR ranges.
SUPPORTED_STRESS_TESTS: tuple[str, ...] = (
    "light_side",
    "light_dark",
    "light_cold",
    "cam_shift_ood",
    "physics_ood",
)


def scene_path_for_task(task_name: str) -> Path:
    """Return the installed MuJoCo scene XML path for `task_name`."""
    validated = validate_task_name(task_name)
    return MENAGERIE_MODEL_DIR / TASK_SCENE_FILES[validated]


def get_q_limits_radians(model: mujoco.MjModel) -> np.ndarray:
    """Return actuator control limits as an array of shape (7, 2)."""
    return np.array([model.actuator(name).ctrlrange for name in ACTUATORS], dtype=np.float64)


def convert_q_scaled_to_radians(model: mujoco.MjModel, q_scaled: np.ndarray) -> np.ndarray:
    """Transform normalized joint vector (7,) to MuJoCo actuator units (radians / metres)."""
    q_arr = np.asarray(q_scaled, dtype=np.float64)
    min_, max_ = get_q_limits_radians(model).T
    fraction = (q_arr + 100.0) / 200.0
    fraction = np.array(fraction, copy=True)
    fraction[-1] = q_arr[-1] / 100.0
    return min_ + fraction * (max_ - min_)


def convert_q_radians_to_scaled(model: mujoco.MjModel, q_radians: np.ndarray) -> np.ndarray:
    """Transform MuJoCo joint vector (7,) to normalized LeRobot units."""
    q_arr = np.asarray(q_radians, dtype=np.float64)
    min_, max_ = get_q_limits_radians(model).T
    fraction = (q_arr - min_) / (max_ - min_)
    q_scaled = fraction * 200.0 - 100.0
    q_scaled = np.array(q_scaled, copy=True)
    q_scaled[-1] = fraction[-1] * 100.0
    return q_scaled


def clip_q(q_scaled: np.ndarray) -> np.ndarray:
    """Return a clipped copy of `q_scaled` within valid normalized bounds."""
    limited = np.clip(np.asarray(q_scaled, dtype=np.float64), -100.0, 100.0)
    limited[-1] = np.clip(limited[-1], 0.0, 100.0)
    return limited


def q_to_dict(q_scaled: np.ndarray) -> dict[str, float]:
    """Convert normalized joint array (7,) to LeRobot feature dict."""
    return {
        f"{name}.pos": float(value)
        for name, value in zip(ACTUATORS, q_scaled, strict=True)
    }


def q_start_array() -> np.ndarray:
    """Return a fresh copy of the default start pose in normalized units."""
    return np.array([Q_START[name] for name in ACTUATORS], dtype=np.float64)


def _sample_separated_xy(
    rng: np.random.Generator,
    count: int,
    pos_min: tuple[float, float],
    pos_max: tuple[float, float],
    min_sep: float,
    max_attempts: int = 500,
) -> list[np.ndarray]:
    """Sample `count` 2D points inside [pos_min, pos_max] at least `min_sep` apart."""
    for _ in range(max_attempts):
        points: list[np.ndarray] = []
        for _ in range(count):
            candidate = rng.uniform(pos_min, pos_max)
            if all(float(np.linalg.norm(candidate - prev)) >= min_sep for prev in points):
                points.append(candidate)
            else:
                break
        if len(points) == count:
            return points
    raise RuntimeError(f"Failed to sample {count} separated cube positions after {max_attempts} tries.")


def _sample_sort_stack_xy(
    rng: np.random.Generator,
    count: int,
    disk_xys: tuple[tuple[float, float], ...] | np.ndarray,
    max_restarts: int = 200,
    tries_per_cube: int = 200,
) -> list[np.ndarray]:
    """Sample sort_stack cube positions: pairwise separated and clear of every disk.

    Places cubes one at a time with per-cube retries (a full restart only when a cube
    cannot be placed), which stays fast for 6 cubes in the tight workspace.
    """
    disks = np.asarray(disk_xys, dtype=np.float64)
    for _ in range(max_restarts):
        points: list[np.ndarray] = []
        for _ in range(count):
            for _ in range(tries_per_cube):
                candidate = rng.uniform(SORT_STACK_POS_MIN, SORT_STACK_POS_MAX)
                if np.min(np.linalg.norm(disks - candidate, axis=1)) < SORT_STACK_DISK_CLEARANCE:
                    continue
                if all(
                    float(np.linalg.norm(candidate - prev)) >= SORT_STACK_MIN_SEPARATION
                    for prev in points
                ):
                    points.append(candidate)
                    break
            else:
                break
        if len(points) == count:
            return points
    raise RuntimeError(f"Failed to sample {count} sort_stack cube positions after {max_restarts} restarts.")


def _sample_adaptive_nodisk_xy(
    rng: np.random.Generator,
    count: int,
    anchor_xy: np.ndarray,
    max_attempts: int = 500,
) -> list[np.ndarray]:
    """Sample separated cube positions with a clear unambiguous base cube closest to `anchor_xy`."""
    for _ in range(max_attempts):
        points = _sample_separated_xy(
            rng, count, ADAPTIVE_NODISK_POS_MIN, ADAPTIVE_NODISK_POS_MAX, MIN_CUBE_SEPARATION
        )
        dists = sorted(float(np.linalg.norm(pt - anchor_xy)) for pt in points)
        if len(dists) < 2 or (dists[1] - dists[0]) >= MIN_BASE_TIE_MARGIN:
            return points
    raise RuntimeError("Failed to sample unambiguous base cube positions for adaptive_stack.")


def _set_cube_pose(data: mujoco.MjData, qpos_adr: int, xy: np.ndarray, yaw_rad: float) -> None:
    """Place a freejoint cube at `xy` on the floor with Z-rotation `yaw_rad`."""
    data.qpos[qpos_adr : qpos_adr + 2] = xy
    data.qpos[qpos_adr + 2] = 0.01
    half_yaw = 0.5 * yaw_rad
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]


def _hide_cube_off_camera(data: mujoco.MjData, qpos_adr: int, slot_index: int) -> None:
    """Park an inactive cube far behind the robot outside all camera fields of view."""
    data.qpos[qpos_adr : qpos_adr + 3] = [-2.0 - 0.25 * slot_index, -2.0, 0.01]
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]


@RobotConfig.register_subclass("yam_sim")
@dataclass
class YAMSimConfig(RobotConfig):
    task_name: str = "pick_cube"
    scene_path: str = ""
    width: int = 128
    height: int = 128
    fps: int = 30
    seed: int | None = None
    include_wrist_cam: bool = True
    weighted_modes: bool = False
    domain_randomization: bool = False
    broad_light_dr: bool = False
    swap_disks: bool = False
    random_swap_disks: bool = False
    stress_test: str | None = None

    def resolved_scene_path(self) -> Path:
        if self.scene_path:
            return Path(self.scene_path)
        return scene_path_for_task(self.task_name)


class YAMSim(Robot):
    config_class = YAMSimConfig
    name = "yam_sim"

    # LeRobot observation camera key -> MuJoCo camera name.
    cameras: ClassVar[dict[str, str]] = {"front": "front", "wrist": "wrist_cam"}

    model: mujoco.MjModel
    data: mujoco.MjData
    renderer: mujoco.Renderer

    def __init__(self, config: YAMSimConfig):
        super().__init__(config)
        validate_task_name(config.task_name)
        if (config.swap_disks or config.random_swap_disks) and config.task_name != "sort_stack":
            raise ValueError(
                "swap_disks / random_swap_disks are only supported for task_name='sort_stack'."
            )
        if config.swap_disks and config.random_swap_disks:
            raise ValueError("swap_disks and random_swap_disks are mutually exclusive.")
        if config.broad_light_dr and not config.domain_randomization:
            raise ValueError("broad_light_dr=True requires domain_randomization=True.")
        if config.stress_test is not None and config.stress_test not in SUPPORTED_STRESS_TESTS:
            supported = ", ".join(SUPPORTED_STRESS_TESTS)
            raise ValueError(
                f"Unsupported stress_test {config.stress_test!r}. Choose from: {supported}."
            )
        self.config = config
        self.connected = False
        self.rng = np.random.default_rng(config.seed)
        self.dr_rng = np.random.default_rng(None if config.seed is None else config.seed + 200_003)
        self.stress_rng = np.random.default_rng(
            None if config.seed is None else config.seed + 400_009
        )
        self.active_cameras: dict[str, str] = (
            dict(self.cameras) if config.include_wrist_cam else {"front": "front"}
        )

    @property
    def _servo_features(self) -> dict[str, type]:
        return {f"{name}.pos": float for name in ACTUATORS}

    @property
    def _camera_features(self) -> dict[str, tuple[int, int, int]]:
        shape = (self.config.height, self.config.width, 3)
        return {name: shape for name in self.active_cameras}

    @property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        """Observation schema: 7 actuator positions and active RGB cameras (HxWx3)."""
        return {**self._servo_features, **self._camera_features}

    @property
    def action_features(self) -> dict[str, type]:
        """Action schema: 7 normalized actuator targets."""
        return self._servo_features

    @property
    def is_connected(self) -> bool:
        return self.connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        """Load the MuJoCo scene, initialize the renderer, and sync simulation timestep."""
        scene_file = self.config.resolved_scene_path()
        if not scene_file.is_file():
            raise FileNotFoundError(
                f"MuJoCo scene not found at {scene_file}. "
                "Run `uv run python scripts/fetch_model.py` or `bash scripts/0-fetch-model.sh` first."
            )

        self.model = mujoco.MjModel.from_xml_path(str(scene_file))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, self.config.height, self.config.width)

        self.obs_qposadr = np.array(
            [self.model.joint(name).qposadr[0] for name in OBSERVED_JOINTS], dtype=np.int64
        )
        self.finger_qposadr = np.array(
            [self.model.joint(name).qposadr[0] for name in FINGER_JOINTS], dtype=np.int64
        )
        self.actuator_ids = np.array(
            [self.model.actuator(name).id for name in ACTUATORS], dtype=np.int64
        )
        cube_names = TASK_CUBE_BODIES[self.config.task_name]
        self.cube_qposadrs: dict[str, int] = {
            name: int(self.model.joint(name).qposadr[0]) for name in cube_names
        }
        self.cube_qposadr = self.cube_qposadrs[cube_names[0]]

        self.mujoco_steps_per_action = round(1.0 / self.config.fps / self.model.opt.timestep)
        self.model.opt.timestep = 1.0 / self.config.fps / self.mujoco_steps_per_action

        # Snapshot nominal visual/physics parameters so domain randomization never drifts.
        self._dr_front_cam_id = int(self.model.camera("front").id)
        self._dr_floor_mat_id = int(self.model.material("groundplane").id)
        self._dr_cube_body_ids = [int(self.model.body(name).id) for name in cube_names]
        self._dr_cube_geom_ids = [int(self.model.geom(name).id) for name in cube_names]
        self._nom_light_pos = self.model.light_pos.copy()
        self._nom_light_dir = self.model.light_dir.copy()
        self._nom_light_diffuse = self.model.light_diffuse.copy()
        self._nom_headlight_diffuse = self.model.vis.headlight.diffuse.copy()
        self._nom_headlight_ambient = self.model.vis.headlight.ambient.copy()
        self._nom_cam_pos = self.model.cam_pos[self._dr_front_cam_id].copy()
        self._nom_floor_rgba = self.model.mat_rgba[self._dr_floor_mat_id].copy()
        self._nom_cube_mass = self.model.body_mass[self._dr_cube_body_ids].copy()
        self._nom_cube_inertia = self.model.body_inertia[self._dr_cube_body_ids].copy()
        self._nom_cube_friction = self.model.geom_friction[self._dr_cube_geom_ids].copy()
        self._nom_cube_rgba = self.model.geom_rgba[self._dr_cube_geom_ids].copy()

        if self.config.task_name == "sort_stack":
            self._target_red_id = int(self.model.geom("target_red").id)
            self._target_green_id = int(self.model.geom("target_green").id)
            self._nom_target_red_xy = self.model.geom_pos[self._target_red_id, :2].copy()
            self._nom_target_green_xy = self.model.geom_pos[self._target_green_id, :2].copy()
            if self.config.swap_disks:
                self.model.geom_pos[self._target_red_id, :2] = self._nom_target_green_xy
                self.model.geom_pos[self._target_green_id, :2] = self._nom_target_red_xy

        self.connected = True
        self._physics_dirty = False
        self.reset()

    def _restore_nominal_model(self) -> None:
        """Restore nominal visual and physical parameters before DR or OOD presets."""
        if self.model.nlight > 0:
            self.model.light_pos[:] = self._nom_light_pos
            self.model.light_dir[:] = self._nom_light_dir
            self.model.light_diffuse[:] = self._nom_light_diffuse
        self.model.vis.headlight.diffuse[:] = self._nom_headlight_diffuse
        self.model.vis.headlight.ambient[:] = self._nom_headlight_ambient
        self.model.cam_pos[self._dr_front_cam_id] = self._nom_cam_pos
        self.model.mat_rgba[self._dr_floor_mat_id] = self._nom_floor_rgba
        for idx, (body_id, geom_id) in enumerate(
            zip(self._dr_cube_body_ids, self._dr_cube_geom_ids, strict=True)
        ):
            self.model.geom_rgba[geom_id] = self._nom_cube_rgba[idx]
            self.model.body_mass[body_id] = self._nom_cube_mass[idx]
            self.model.body_inertia[body_id] = self._nom_cube_inertia[idx]
            self.model.geom_friction[geom_id] = self._nom_cube_friction[idx]

    def _apply_domain_randomization(self) -> bool:
        """Apply visual and physical DR around nominal parameters; return True if mass/inertia changed."""
        if not self.config.domain_randomization:
            return False

        # 1. Directional lighting position, direction (shadows), and brightness jitter.
        if self.model.nlight > 0:
            self.model.light_pos[0] = self._nom_light_pos[0] + self.dr_rng.uniform(
                [-0.8, -0.8, -0.8], [0.8, 0.8, 0.8]
            )
            dir_span = 0.55 if self.config.broad_light_dr else 0.35
            light_dir = self._nom_light_dir[0] + self.dr_rng.uniform(
                [-dir_span, -dir_span, 0.0], [dir_span, dir_span, 0.0]
            )
            self.model.light_dir[0] = light_dir / max(float(np.linalg.norm(light_dir)), 1e-6)
            if self.config.broad_light_dr:
                brightness = float(self.dr_rng.uniform(0.45, 1.30))
                tint = self.dr_rng.uniform(0.75, 1.15, size=3)
                self.model.light_diffuse[0] = np.clip(
                    self._nom_light_diffuse[0] * brightness * tint, 0.12, 1.0
                )
                hl_scale = float(self.dr_rng.uniform(0.45, 1.15))
                self.model.vis.headlight.diffuse[:] = np.clip(
                    self._nom_headlight_diffuse * hl_scale * tint, 0.10, 1.0
                )
                self.model.vis.headlight.ambient[:] = np.clip(
                    self._nom_headlight_ambient * hl_scale * tint, 0.05, 0.8
                )
            else:
                brightness = float(self.dr_rng.uniform(0.75, 1.25))
                self.model.light_diffuse[0] = np.clip(
                    self._nom_light_diffuse[0] * brightness, 0.2, 1.0
                )

        # 2. Front camera extrinsics jitter (+/- 1.5 cm).
        self.model.cam_pos[self._dr_front_cam_id] = self._nom_cam_pos + self.dr_rng.uniform(
            -0.015, 0.015, size=3
        )

        # 3. Floor tint and subtle cube shade jitter.
        floor_rgba = self._nom_floor_rgba.copy()
        floor_rgba[:3] = np.clip(floor_rgba[:3] + self.dr_rng.uniform(-0.12, 0.12, size=3), 0.1, 1.0)
        self.model.mat_rgba[self._dr_floor_mat_id] = floor_rgba

        for idx, (body_id, geom_id) in enumerate(
            zip(self._dr_cube_body_ids, self._dr_cube_geom_ids, strict=True)
        ):
            shade = float(self.dr_rng.uniform(0.85, 1.15))
            rgba = self._nom_cube_rgba[idx].copy()
            rgba[:3] = np.clip(rgba[:3] * shade, 0.05, 1.0)
            self.model.geom_rgba[geom_id] = rgba

            # 4. Cube mass + inertia (0.7x..1.4x) and sliding friction (0.75x..1.35x).
            mass_scale = float(self.dr_rng.uniform(0.7, 1.4))
            self.model.body_mass[body_id] = self._nom_cube_mass[idx] * mass_scale
            self.model.body_inertia[body_id] = self._nom_cube_inertia[idx] * mass_scale
            friction = self._nom_cube_friction[idx].copy()
            friction[0] *= float(self.dr_rng.uniform(0.75, 1.35))
            self.model.geom_friction[geom_id] = friction

        return True

    def _apply_stress_test(self) -> bool:
        """Apply a controlled OOD perturbation outside the training DR distribution."""
        preset = self.config.stress_test
        if preset is None:
            return False

        if preset == "light_side":
            if self.model.nlight > 0:
                self.model.light_pos[0] = np.array([2.2, 1.5, 1.8], dtype=np.float64)
                # Aim from light_pos toward the workspace (~(0.25, 0.15, 0)) for crisp side shadows.
                side_dir = np.array([-0.65, -0.45, -0.60], dtype=np.float64)
                self.model.light_dir[0] = side_dir / float(np.linalg.norm(side_dir))
                self.model.light_diffuse[0] = np.array([1.0, 0.95, 0.85], dtype=np.float32)
            self.model.vis.headlight.diffuse[:] = [0.35, 0.35, 0.35]
            self.model.vis.headlight.ambient[:] = [0.15, 0.15, 0.15]
        elif preset == "light_dark":
            if self.model.nlight > 0:
                self.model.light_diffuse[0] = np.array([0.28, 0.28, 0.30], dtype=np.float32)
            self.model.vis.headlight.diffuse[:] = [0.22, 0.22, 0.24]
            self.model.vis.headlight.ambient[:] = [0.09, 0.09, 0.11]
        elif preset == "light_cold":
            if self.model.nlight > 0:
                self.model.light_diffuse[0] = np.array([0.40, 0.65, 1.00], dtype=np.float32)
            self.model.vis.headlight.diffuse[:] = [0.35, 0.50, 0.80]
            self.model.vis.headlight.ambient[:] = [0.15, 0.25, 0.45]
        elif preset == "cam_shift_ood":
            signs = self.stress_rng.choice(np.array([-1.0, 1.0]), size=3)
            mags = self.stress_rng.uniform(0.022, 0.035, size=3)
            self.model.cam_pos[self._dr_front_cam_id] = self._nom_cam_pos + signs * mags
        elif preset == "physics_ood":
            for idx, (body_id, geom_id) in enumerate(
                zip(self._dr_cube_body_ids, self._dr_cube_geom_ids, strict=True)
            ):
                self.model.body_mass[body_id] = self._nom_cube_mass[idx] * 2.2
                self.model.body_inertia[body_id] = self._nom_cube_inertia[idx] * 2.2
                friction = self._nom_cube_friction[idx].copy()
                friction[0] *= 0.50
                self.model.geom_friction[geom_id] = friction
            return True
        return False

    def _reset_objects(self) -> None:
        """Randomize task objects (position and, for stacking tasks, random yaw orientation)."""
        if self.config.task_name == "pick_cube":
            self.data.qpos[self.cube_qposadr : self.cube_qposadr + 2] = self.rng.uniform(
                CUBE_POS_MIN, CUBE_POS_MAX
            )
            return

        if self.config.task_name == "adaptive_stack":
            if self.config.weighted_modes:
                mode_idx = int(
                    self.rng.choice(len(ADAPTIVE_MODES), p=ADAPTIVE_MODE_WEIGHTS_WEIGHTED)
                )
            else:
                mode_idx = int(self.rng.integers(0, len(ADAPTIVE_MODES)))
            has_disk, num_cubes = ADAPTIVE_MODES[mode_idx]
            disk_id = self.model.geom("target_red").id
            self.model.geom_pos[disk_id, 2] = DISK_VISIBLE_Z if has_disk else DISK_HIDDEN_Z
            self.model.geom_rgba[disk_id, 3] = 1.0 if has_disk else 0.0

            cube_names = TASK_CUBE_BODIES["adaptive_stack"]
            if has_disk:
                positions = _sample_separated_xy(
                    self.rng, num_cubes, RED3_POS_MIN, RED3_POS_MAX, MIN_CUBE_SEPARATION
                )
            else:
                anchor_xy = self.model.geom_pos[disk_id, :2].copy()
                positions = _sample_adaptive_nodisk_xy(self.rng, num_cubes, anchor_xy)

            for idx, name in enumerate(cube_names):
                adr = self.cube_qposadrs[name]
                if idx < num_cubes:
                    yaw = float(self.rng.uniform(-np.pi, np.pi))
                    _set_cube_pose(self.data, adr, positions[idx], yaw)
                else:
                    _hide_cube_off_camera(self.data, adr, idx)
            return

        if self.config.task_name == "sort_stack":
            if self.config.random_swap_disks:
                swapped = bool(self.rng.integers(0, 2))
                if swapped:
                    self.model.geom_pos[self._target_red_id, :2] = self._nom_target_green_xy
                    self.model.geom_pos[self._target_green_id, :2] = self._nom_target_red_xy
                else:
                    self.model.geom_pos[self._target_red_id, :2] = self._nom_target_red_xy
                    self.model.geom_pos[self._target_green_id, :2] = self._nom_target_green_xy
            cube_names = TASK_CUBE_BODIES["sort_stack"]
            disk_xys = np.array(
                [self.model.geom(disk).pos[:2] for disk in ("target_red", "target_green")]
            )
            positions = _sample_sort_stack_xy(self.rng, len(cube_names), disk_xys)
            for name, xy in zip(cube_names, positions, strict=True):
                yaw = float(self.rng.uniform(-np.pi, np.pi))
                _set_cube_pose(self.data, self.cube_qposadrs[name], xy, yaw)
            return

        cube_names = TASK_CUBE_BODIES[self.config.task_name]
        pos_min, pos_max = (
            (RED3_POS_MIN, RED3_POS_MAX)
            if self.config.task_name == "stack_red_3"
            else (STACK_POS_MIN, STACK_POS_MAX)
        )
        positions = _sample_separated_xy(
            self.rng,
            len(cube_names),
            pos_min,
            pos_max,
            MIN_CUBE_SEPARATION,
        )
        for name, xy in zip(cube_names, positions, strict=True):
            adr = self.cube_qposadrs[name]
            yaw = float(self.rng.uniform(-np.pi, np.pi))
            _set_cube_pose(self.data, adr, xy, yaw)

    def reset(self) -> None:
        """Reset arm to Q_START (with both fingers synced) and randomize task objects."""
        # Restore nominal parameters, apply DR / OOD preset, and refresh derived constants once.
        self._restore_nominal_model()
        dr_physics = self._apply_domain_randomization()
        ood_physics = self._apply_stress_test()
        if dr_physics or ood_physics or self._physics_dirty:
            mujoco.mj_setConst(self.model, self.data)
            self._physics_dirty = dr_physics or ood_physics
        mujoco.mj_resetData(self.model, self.data)
        q_start_rad = convert_q_scaled_to_radians(self.model, q_start_array())
        self.data.qpos[self.obs_qposadr] = q_start_rad
        # Mirror gripper position onto both coupled parallel fingers.
        self.data.qpos[self.finger_qposadr] = q_start_rad[-1]
        self.data.ctrl[self.actuator_ids] = q_start_rad
        self._reset_objects()
        mujoco.mj_forward(self.model, self.data)

    def get_observation(self) -> RobotObservation:
        """Read normalized joint positions and render active camera RGB frames."""
        q_radians = self.data.qpos[self.obs_qposadr]
        q_scaled = convert_q_radians_to_scaled(self.model, q_radians)
        observation: RobotObservation = q_to_dict(q_scaled)

        for name, camera in self.active_cameras.items():
            self.renderer.update_scene(self.data, camera=camera)
            observation[name] = self.renderer.render()

        return observation

    def send_action(self, action: RobotAction) -> RobotAction:
        """Clip action, apply to MuJoCo actuators, and advance physics one control tick."""
        if action.get("reset"):
            self.reset()

        target = clip_q(np.array([action[f"{name}.pos"] for name in ACTUATORS], dtype=np.float64))
        self.data.ctrl[self.actuator_ids] = convert_q_scaled_to_radians(self.model, target)
        for _ in range(self.mujoco_steps_per_action):
            mujoco.mj_step(self.model, self.data)

        return q_to_dict(target)

    def disconnect(self) -> None:
        if self.connected:
            self.renderer.close()
            self.connected = False

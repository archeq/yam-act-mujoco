"""Record episodes with the scripted 6-DoF IK expert into a LeRobot dataset.

Supports DART (Disturbances for Augmenting Robot Trajectories) via correlated
AR(1) action noise applied to the executed command while saving the clean
corrective expert action, weighted mode sampling, and Domain Randomization.

Usage:
    uv run python -m yam_sim.record_auto \
        --task_name=adaptive_stack \
        --weighted_modes=true \
        --dart_noise_std=0.8 \
        --domain_randomization=true \
        --dataset.repo_id=<user>/<name> [flags...]
"""

from dataclasses import dataclass, field
import logging

import numpy as np
from lerobot.configs import parser
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset, VideoEncodingManager
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.utils.rerun_visualization import init_rerun, log_rerun_data, shutdown_rerun
from lerobot.utils.utils import init_logging

from yam_sim.expert import Expert
from yam_sim.robot import ARM_JOINTS, YAMSim, YAMSimConfig, clip_q, q_to_dict
from yam_sim.task import default_task_description, is_episode_successful, validate_task_name

logger = logging.getLogger(__name__)


def step_dart_noise(
    prev_noise: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
    ar_coeff: float,
) -> np.ndarray:
    """Advance an AR(1) correlated Gaussian noise vector for the 6 arm joints."""
    if noise_std <= 0.0:
        return np.zeros(len(ARM_JOINTS), dtype=np.float64)
    rho = float(np.clip(ar_coeff, 0.0, 0.99))
    innovation_scale = noise_std * float(np.sqrt(max(0.0, 1.0 - rho * rho)))
    return rho * prev_noise + rng.normal(0.0, innovation_scale, size=len(ARM_JOINTS))


def apply_dart_perturbation(q_clean: np.ndarray, arm_noise: np.ndarray) -> np.ndarray:
    """Return a clipped copy of `q_clean` with DART noise applied only to the 6 arm joints."""
    perturbed = np.array(q_clean, dtype=np.float64, copy=True)
    perturbed[: len(ARM_JOINTS)] += arm_noise
    return clip_q(perturbed)


@dataclass
class RecordAutoConfig:
    dataset: DatasetRecordConfig = field(default_factory=DatasetRecordConfig)
    task_name: str = "pick_cube"
    include_wrist_cam: bool = True
    weighted_modes: bool = False
    domain_randomization: bool = False
    broad_light_dr: bool = False
    random_swap_disks: bool = False
    dart_noise_std: float = 0.0
    dart_ar_coeff: float = 0.7
    seed: int | None = None
    display_data: bool = False


class AutoRecorder:
    """Runs the scripted expert in MuJoCo and saves only successful episodes."""

    def __init__(self, cfg: RecordAutoConfig):
        self.cfg = cfg
        self.task_name = validate_task_name(cfg.task_name)
        self.task_prompt = cfg.dataset.single_task or default_task_description(self.task_name)
        self.noise_rng = np.random.default_rng(None if cfg.seed is None else cfg.seed + 100_003)
        self.robot = YAMSim(
            YAMSimConfig(
                task_name=self.task_name,
                fps=cfg.dataset.fps,
                seed=cfg.seed,
                include_wrist_cam=cfg.include_wrist_cam,
                weighted_modes=cfg.weighted_modes,
                domain_randomization=cfg.domain_randomization,
                broad_light_dr=cfg.broad_light_dr,
                random_swap_disks=cfg.random_swap_disks,
            )
        )
        self.dataset = self._create_dataset()
        self.robot.connect()
        self.expert = Expert(self.robot.model, cfg.dataset.fps, task_name=self.task_name)
        if cfg.display_data:
            init_rerun(session_name=f"yam_recording_{self.task_name}")

    def _create_dataset(self) -> LeRobotDataset:
        dataset_cfg = self.cfg.dataset
        dataset_features = {
            **hw_to_dataset_features(self.robot.action_features, ACTION, dataset_cfg.video),
            **hw_to_dataset_features(self.robot.observation_features, OBS_STR, dataset_cfg.video),
        }

        dataset_cfg.stamp_repo_id()
        return LeRobotDataset.create(
            dataset_cfg.repo_id,
            dataset_cfg.fps,
            dataset_features,
            root=dataset_cfg.root,
            robot_type=self.robot.name,
            use_videos=dataset_cfg.video,
            rgb_encoder=dataset_cfg.rgb_encoder,
            streaming_encoding=dataset_cfg.streaming_encoding,
        )

    def record(self) -> None:
        num_episodes = self.cfg.dataset.num_episodes
        attempts = 0
        max_attempts = max(2 * num_episodes, num_episodes + 5)

        with VideoEncodingManager(self.dataset):
            while self.dataset.num_episodes < num_episodes and attempts < max_attempts:
                attempts += 1
                self.run_episode()
                if is_episode_successful(self.robot.model, self.robot.data, self.task_name):
                    self.dataset.save_episode()
                    logger.info(
                        "Attempt %d: saved episode %d/%d (%s).",
                        attempts,
                        self.dataset.num_episodes,
                        num_episodes,
                        self.task_name,
                    )
                else:
                    self.dataset.clear_episode_buffer()
                    logger.warning("Attempt %d: failed, discarded (%s).", attempts, self.task_name)

    def run_episode(self) -> None:
        self.robot.reset()
        arm_noise = np.zeros(len(ARM_JOINTS), dtype=np.float64)
        for q_target in self.expert.plan_trajectory(self.robot.data):
            observation = self.robot.get_observation()
            # Record the clean corrective expert action; execute perturbed DART action.
            recorded_action = q_to_dict(q_target)
            if self.cfg.dart_noise_std > 0.0:
                arm_noise = step_dart_noise(
                    arm_noise,
                    self.noise_rng,
                    self.cfg.dart_noise_std,
                    self.cfg.dart_ar_coeff,
                )
                exec_action = q_to_dict(apply_dart_perturbation(q_target, arm_noise))
            else:
                exec_action = recorded_action

            self.robot.send_action(exec_action)
            self.dataset.add_frame(
                {
                    **build_dataset_frame(self.dataset.features, observation, prefix=OBS_STR),
                    **build_dataset_frame(self.dataset.features, recorded_action, prefix=ACTION),
                    "task": self.task_prompt,
                }
            )

            if self.cfg.display_data:
                log_rerun_data(observation=observation, action=recorded_action)

    def close(self) -> None:
        self.robot.disconnect()
        if self.cfg.display_data:
            shutdown_rerun()


@parser.wrap()
def record_auto(cfg: RecordAutoConfig) -> LeRobotDataset:
    init_logging()
    recorder = AutoRecorder(cfg)
    try:
        recorder.record()
    finally:
        recorder.close()

    if cfg.dataset.push_to_hub and recorder.dataset.num_episodes > 0:
        recorder.dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
    return recorder.dataset


def main() -> None:
    record_auto()


if __name__ == "__main__":
    main()

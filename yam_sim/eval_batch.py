"""Batch evaluation of a trained LeRobot policy or the scripted expert on YAMSim.

Works with any LeRobot policy architecture (ACT, Diffusion, SmolVLA, etc.) from a
local checkpoint directory or a Hugging Face Hub repository ID. Optionally records
front-camera MP4 videos, saves a structured JSON summary, and streams to Rerun.

Usage:
    # Evaluate the scripted expert on 20 random episodes:
    uv run python -m yam_sim.eval_batch --mode=expert --num-episodes=20 --seed=0

    # Evaluate a trained policy checkpoint (or HF Hub repo) with video + JSON report:
    uv run python -m yam_sim.eval_batch \
        --mode=policy \
        --policy-path=outputs/train/act-yam-pick-cube/checkpoints/last/pretrained_model \
        --num-episodes=10 \
        --seed=1000 \
        --video-dir=outputs/eval/act-yam-pick-cube_last/videos \
        --results=outputs/eval/act-yam-pick-cube_last/results.json
"""

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from yam_sim.expert import Expert
from yam_sim.robot import (
    ACTUATORS,
    YAMSim,
    YAMSimConfig,
    convert_q_radians_to_scaled,
    q_to_dict,
)
from yam_sim.task import TASK_DESCRIPTION, cube_to_target_distance, is_episode_successful

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeResult:
    """Immutable per-episode evaluation metrics."""

    episode: int
    success: bool
    cube_start_xy: tuple[float, float]
    final_distance_to_disk_m: float
    final_cube_z_m: float
    final_gripper_pos: float
    first_on_disk_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode": self.episode,
            "success": self.success,
            "cube_start_xy": [round(self.cube_start_xy[0], 4), round(self.cube_start_xy[1], 4)],
            "final_distance_to_disk_m": round(self.final_distance_to_disk_m, 4),
            "final_cube_z_m": round(self.final_cube_z_m, 4),
            "final_gripper_pos": round(self.final_gripper_pos, 2),
            "first_on_disk_s": (
                round(self.first_on_disk_s, 3) if self.first_on_disk_s is not None else None
            ),
        }


def pick_device(name: str | None) -> torch.device:
    """Return the explicitly requested device or the best available (cuda > mps > cpu)."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VideoWriter:
    """Encode front-camera RGB frames of one episode into an MP4 file using PyAV."""

    def __init__(
        self,
        robot: YAMSim,
        path: Path,
        fps: int,
        width: int = 320,
        height: int = 240,
    ):
        import av

        self.robot = robot
        self.av = av
        self.renderer = mujoco.Renderer(robot.model, height, width)
        self.container = av.open(str(path), mode="w")
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"

    def add(self) -> None:
        self.renderer.update_scene(self.robot.data, camera="front")
        frame = self.av.VideoFrame.from_ndarray(self.renderer.render(), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        self.renderer.close()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _collect_episode_result(
    robot: YAMSim,
    episode_idx: int,
    cube_start_xy: np.ndarray,
    first_on_disk_s: float | None,
) -> EpisodeResult:
    ok = is_episode_successful(robot.model, robot.data)
    dist = cube_to_target_distance(robot.model, robot.data)
    cube_z = float(robot.data.body("cube").xpos[2])
    q_scaled = convert_q_radians_to_scaled(robot.model, robot.data.qpos[robot.obs_qposadr])
    return EpisodeResult(
        episode=episode_idx,
        success=ok,
        cube_start_xy=(float(cube_start_xy[0]), float(cube_start_xy[1])),
        final_distance_to_disk_m=dist,
        final_cube_z_m=cube_z,
        final_gripper_pos=float(q_scaled[-1]),
        first_on_disk_s=first_on_disk_s,
    )


def _format_episode_line(result: EpisodeResult, total: int) -> str:
    status = "OK  " if result.success else "FAIL"
    return (
        f"Episode {result.episode + 1:02d}/{total}: {status} | "
        f"dist={result.final_distance_to_disk_m * 100:.2f} cm | "
        f"z={result.final_cube_z_m * 100:.2f} cm | "
        f"gripper={result.final_gripper_pos:.1f}"
    )


def _load_policy(policy_path: str, device: torch.device) -> tuple[Any, Any, Any, str]:
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies import get_policy_class, make_pre_post_processors

    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path
    policy_cfg.device = device.type

    policy = get_policy_class(policy_cfg.type).from_pretrained(policy_path, config=policy_cfg)
    policy.to(device).eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_path,
        preprocessor_overrides={"device_processor": {"device": device.type}},
    )
    logger.info("Loaded policy %s from %s on %s.", policy_cfg.type, policy_path, device)
    return policy, preprocessor, postprocessor, str(policy_cfg.type)


def _evaluate_expert(
    robot: YAMSim,
    num_episodes: int,
    video_dir: Path | None = None,
    display_data: bool = False,
) -> list[EpisodeResult]:
    expert = Expert(robot.model, robot.config.fps)
    log_rerun = _get_rerun_logger(display_data)
    results: list[EpisodeResult] = []

    for ep in range(num_episodes):
        robot.reset()
        start_xy = robot.data.body("cube").xpos[:2].copy()
        first_on_disk_s: float | None = None
        video = VideoWriter(robot, video_dir / f"episode_{ep:02d}.mp4", robot.config.fps) if video_dir else None

        try:
            for step, q_target in enumerate(expert.plan_trajectory(robot.data)):
                obs = robot.get_observation() if display_data else None
                action = q_to_dict(q_target)
                robot.send_action(action)
                if video is not None:
                    video.add()
                if log_rerun is not None and obs is not None:
                    log_rerun(observation=obs, action=action)
                if first_on_disk_s is None and is_episode_successful(robot.model, robot.data):
                    first_on_disk_s = (step + 1) / robot.config.fps
        finally:
            if video is not None:
                video.close()

        result = _collect_episode_result(robot, ep, start_xy, first_on_disk_s)
        results.append(result)
        print(_format_episode_line(result, num_episodes))

    return results


def _evaluate_policy(
    robot: YAMSim,
    policy_path: str,
    num_episodes: int,
    duration_s: float,
    device: torch.device,
    task: str = TASK_DESCRIPTION,
    video_dir: Path | None = None,
    display_data: bool = False,
) -> tuple[list[EpisodeResult], str]:
    from lerobot.common.control_utils import predict_action
    from lerobot.utils.constants import OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    policy, preprocessor, postprocessor, policy_type = _load_policy(policy_path, device)
    obs_features = hw_to_dataset_features(robot.observation_features, OBS_STR)
    log_rerun = _get_rerun_logger(display_data)

    steps = round(duration_s * robot.config.fps)
    results: list[EpisodeResult] = []

    for ep in range(num_episodes):
        robot.reset()
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

        start_xy = robot.data.body("cube").xpos[:2].copy()
        first_on_disk_s: float | None = None
        video = VideoWriter(robot, video_dir / f"episode_{ep:02d}.mp4", robot.config.fps) if video_dir else None

        try:
            for step in range(steps):
                obs = robot.get_observation()
                frame = build_dataset_frame(obs_features, obs, prefix=OBS_STR)
                action_tensor = predict_action(
                    frame,
                    policy,
                    device,
                    preprocessor,
                    postprocessor,
                    use_amp=False,
                    task=task,
                    robot_type=robot.name,
                )
                action = q_to_dict(action_tensor.squeeze(0).cpu().numpy()[: len(ACTUATORS)])
                robot.send_action(action)

                if video is not None:
                    video.add()
                if log_rerun is not None:
                    log_rerun(observation=obs, action=action)
                if first_on_disk_s is None and is_episode_successful(robot.model, robot.data):
                    first_on_disk_s = (step + 1) / robot.config.fps
        finally:
            if video is not None:
                video.close()

        result = _collect_episode_result(robot, ep, start_xy, first_on_disk_s)
        results.append(result)
        print(_format_episode_line(result, num_episodes))

    return results, policy_type


def _get_rerun_logger(display_data: bool) -> Any | None:
    if not display_data:
        return None
    from lerobot.utils.rerun_visualization import log_rerun_data

    return log_rerun_data


def _write_results_json(
    path: Path,
    *,
    mode: str,
    policy: str | None,
    policy_type: str | None,
    seed: int,
    duration_s: float,
    results: list[EpisodeResult],
) -> None:
    successes = sum(int(r.success) for r in results)
    mean_dist = float(np.mean([r.final_distance_to_disk_m for r in results])) if results else 0.0
    payload = {
        "mode": mode,
        "policy": policy,
        "policy_type": policy_type,
        "seed": seed,
        "duration_s": duration_s,
        "num_episodes": len(results),
        "successes": successes,
        "success_rate": round(successes / max(1, len(results)), 4),
        "mean_distance_to_disk_m": round(mean_dist, 4),
        "episodes": [r.to_dict() for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch evaluation on YAMSim pick-and-place.")
    parser.add_argument("--mode", choices=("expert", "policy"), default="expert")
    parser.add_argument(
        "--policy-path",
        type=str,
        default=None,
        help="Local pretrained_model checkpoint directory or Hugging Face Hub repo ID.",
    )
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto if omitted)")
    parser.add_argument("--task", type=str, default=TASK_DESCRIPTION)
    parser.add_argument("--video-dir", type=Path, default=None, help="Save front-camera MP4 per episode")
    parser.add_argument("--results", type=Path, default=None, help="Save JSON summary to this path")
    parser.add_argument("--display-data", action="store_true", help="Stream cameras and actions to Rerun")
    return parser.parse_args()


def main() -> None:
    from lerobot.utils.utils import init_logging

    args = _parse_args()
    init_logging()
    device = pick_device(args.device)

    if args.video_dir is not None:
        args.video_dir.mkdir(parents=True, exist_ok=True)

    if args.display_data:
        from lerobot.utils.rerun_visualization import init_rerun

        init_rerun(session_name="yam_eval")

    robot = YAMSim(YAMSimConfig(fps=args.fps, seed=args.seed))
    robot.connect()
    policy_type: str | None = None
    try:
        if args.mode == "expert":
            results = _evaluate_expert(
                robot,
                args.num_episodes,
                video_dir=args.video_dir,
                display_data=args.display_data,
            )
        else:
            if not args.policy_path:
                raise SystemExit("--policy-path is required when --mode=policy")
            results, policy_type = _evaluate_policy(
                robot,
                args.policy_path,
                args.num_episodes,
                args.duration,
                device,
                task=args.task,
                video_dir=args.video_dir,
                display_data=args.display_data,
            )
    finally:
        robot.disconnect()
        if args.display_data:
            from lerobot.utils.rerun_visualization import shutdown_rerun

            shutdown_rerun()

    successes = sum(int(r.success) for r in results)
    rate = 100.0 * successes / max(1, len(results))
    mean_cm = float(np.mean([r.final_distance_to_disk_m for r in results])) * 100.0 if results else 0.0
    print(f"\nResult: {successes}/{len(results)} ({rate:.1f}%) | mean dist={mean_cm:.2f} cm")

    if args.results is not None:
        _write_results_json(
            args.results,
            mode=args.mode,
            policy=args.policy_path,
            policy_type=policy_type,
            seed=args.seed,
            duration_s=args.duration,
            results=results,
        )
        print(f"Saved JSON summary: {args.results}")


if __name__ == "__main__":
    main()

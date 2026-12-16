"""Batch evaluation of a trained LeRobot policy or the scripted expert on YAMSim.

Supports `pick_cube`, `stack_cubes` (2-cube 6-DoF yaw-aligned stacking),
`stack_cubes_3` (3-cube tower), `stack_red_3`, `adaptive_stack`, and `sort_stack`
(red and green towers on matching disks). Works with any LeRobot policy architecture (ACT,
Diffusion, SmolVLA, etc.) from a local checkpoint directory or HF Hub repo ID.

Usage:
    # Evaluate the 6-DoF stacking expert on 20 random episodes:
    uv run python -m yam_sim.eval_batch --mode=expert --task-name=stack_cubes --num-episodes=20

    # Evaluate a trained policy checkpoint (or HF Hub repo) with video + JSON report:
    uv run python -m yam_sim.eval_batch \
        --mode=policy \
        --task-name=stack_cubes \
        --policy-path=outputs/train/act-yam-stack-cubes/checkpoints/last/pretrained_model \
        --num-episodes=20 \
        --seed=1000 \
        --video-dir=outputs/eval/act-yam-stack-cubes_last/videos \
        --results=outputs/eval/act-yam-stack-cubes_last/results.json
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
    SUPPORTED_STRESS_TESTS,
    YAMSim,
    YAMSimConfig,
    convert_q_radians_to_scaled,
    q_to_dict,
)
from yam_sim.task import (
    SUPPORTED_TASKS,
    TASK_CUBE_BODIES,
    default_task_description,
    is_episode_successful,
    task_metrics,
    validate_task_name,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeResult:
    """Immutable per-episode evaluation metrics."""

    episode: int
    success: bool
    cube_start_xy: tuple[float, float]
    final_error_m: float
    final_cube_z_m: float
    final_gripper_pos: float
    first_success_s: float | None
    final_yaw_error_deg: float | None = None
    tower_height: int | None = None
    target_height: int | None = None
    scenario_tag: str | None = None
    red_tower_height: int | None = None
    green_tower_height: int | None = None

    @property
    def final_distance_to_disk_m(self) -> float:
        """Backwards-compatible alias for `final_error_m`."""
        return self.final_error_m

    @property
    def first_on_disk_s(self) -> float | None:
        """Backwards-compatible alias for `first_success_s`."""
        return self.first_success_s

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "episode": self.episode,
            "success": self.success,
            "cube_start_xy": [round(self.cube_start_xy[0], 4), round(self.cube_start_xy[1], 4)],
            "final_error_m": round(self.final_error_m, 4),
            "final_distance_to_disk_m": round(self.final_error_m, 4),
            "final_cube_z_m": round(self.final_cube_z_m, 4),
            "final_gripper_pos": round(self.final_gripper_pos, 2),
            "first_on_disk_s": (
                round(self.first_success_s, 3) if self.first_success_s is not None else None
            ),
        }
        if self.final_yaw_error_deg is not None:
            payload["final_yaw_error_deg"] = round(self.final_yaw_error_deg, 2)
        if self.tower_height is not None:
            payload["tower_height"] = self.tower_height
        if self.target_height is not None:
            payload["target_height"] = self.target_height
        if self.scenario_tag is not None:
            payload["scenario_tag"] = self.scenario_tag
        if self.red_tower_height is not None:
            payload["red_tower_height"] = self.red_tower_height
        if self.green_tower_height is not None:
            payload["green_tower_height"] = self.green_tower_height
        return payload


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
    first_success_s: float | None,
) -> EpisodeResult:
    task_name = robot.config.task_name
    ok = is_episode_successful(robot.model, robot.data, task_name)
    metrics = task_metrics(robot.model, robot.data, task_name)
    q_scaled = convert_q_radians_to_scaled(robot.model, robot.data.qpos[robot.obs_qposadr])
    yaw_err = metrics["yaw_error_deg"]
    tower_h = metrics.get("tower_height")
    target_h = metrics.get("target_height")
    scenario = metrics.get("scenario_tag")
    red_h = metrics.get("red_tower_height")
    green_h = metrics.get("green_tower_height")
    return EpisodeResult(
        episode=episode_idx,
        success=ok,
        cube_start_xy=(float(cube_start_xy[0]), float(cube_start_xy[1])),
        final_error_m=float(metrics["primary_error_m"]),
        final_cube_z_m=float(metrics["top_cube_z_m"]),
        final_gripper_pos=float(q_scaled[-1]),
        first_success_s=first_success_s,
        final_yaw_error_deg=float(yaw_err) if yaw_err is not None else None,
        tower_height=int(tower_h) if tower_h is not None else None,
        target_height=int(target_h) if target_h is not None else None,
        scenario_tag=str(scenario) if scenario is not None else None,
        red_tower_height=int(red_h) if red_h is not None else None,
        green_tower_height=int(green_h) if green_h is not None else None,
    )


def _format_episode_line(result: EpisodeResult, total: int) -> str:
    status = "OK  " if result.success else "FAIL"
    scenario_part = f" [{result.scenario_tag:9s}]" if result.scenario_tag else ""
    yaw_part = (
        f" | yaw={result.final_yaw_error_deg:.1f}°"
        if result.final_yaw_error_deg is not None
        else ""
    )
    if result.tower_height is not None and result.target_height is not None:
        tower_part = f" | tower={result.tower_height}/{result.target_height}"
    elif result.tower_height is not None:
        tower_part = f" | tower={result.tower_height}"
    else:
        tower_part = ""
    if result.red_tower_height is not None and result.green_tower_height is not None:
        tower_part += f" (red={result.red_tower_height} green={result.green_tower_height})"
    return (
        f"Episode {result.episode + 1:02d}/{total}:{scenario_part} {status} | "
        f"err={result.final_error_m * 100:.2f} cm | "
        f"z={result.final_cube_z_m * 100:.2f} cm{yaw_part}{tower_part} | "
        f"gripper={result.final_gripper_pos:.1f}"
    )


def _load_policy(
    policy_path: str,
    device: torch.device,
    temporal_ensemble_coeff: float | None = None,
    n_action_steps: int | None = None,
) -> tuple[Any, Any, Any, str]:
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies import get_policy_class, make_pre_post_processors

    if temporal_ensemble_coeff is not None and n_action_steps is not None and n_action_steps != 1:
        raise ValueError("--n-action-steps cannot be combined with --temporal-ensemble-coeff (which forces 1).")

    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path
    policy_cfg.device = device.type
    if temporal_ensemble_coeff is not None and hasattr(policy_cfg, "temporal_ensemble_coeff"):
        policy_cfg.temporal_ensemble_coeff = temporal_ensemble_coeff
        if hasattr(policy_cfg, "n_action_steps"):
            policy_cfg.n_action_steps = 1
    elif n_action_steps is not None and hasattr(policy_cfg, "n_action_steps"):
        chunk_size = getattr(policy_cfg, "chunk_size", n_action_steps)
        if not 1 <= n_action_steps <= chunk_size:
            raise ValueError(f"--n-action-steps must be between 1 and chunk_size ({chunk_size}), got {n_action_steps}.")
        policy_cfg.n_action_steps = n_action_steps

    policy = get_policy_class(policy_cfg.type).from_pretrained(policy_path, config=policy_cfg)
    policy.to(device).eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_path,
        preprocessor_overrides={"device_processor": {"device": device.type}},
    )
    logger.info(
        "Loaded policy %s from %s on %s (temporal_ensemble_coeff=%s, n_action_steps=%s).",
        policy_cfg.type,
        policy_path,
        device,
        getattr(policy_cfg, "temporal_ensemble_coeff", None),
        getattr(policy_cfg, "n_action_steps", None),
    )
    return policy, preprocessor, postprocessor, str(policy_cfg.type)


def _primary_cube_xy(robot: YAMSim) -> np.ndarray:
    primary_body = TASK_CUBE_BODIES[robot.config.task_name][0]
    return robot.data.body(primary_body).xpos[:2].copy()


def _evaluate_expert(
    robot: YAMSim,
    num_episodes: int,
    video_dir: Path | None = None,
    display_data: bool = False,
) -> list[EpisodeResult]:
    task_name = robot.config.task_name
    expert = Expert(robot.model, robot.config.fps, task_name=task_name)
    log_rerun = _get_rerun_logger(display_data)
    results: list[EpisodeResult] = []

    for ep in range(num_episodes):
        robot.reset()
        start_xy = _primary_cube_xy(robot)
        first_success_s: float | None = None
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
                if first_success_s is None and is_episode_successful(robot.model, robot.data, task_name):
                    first_success_s = (step + 1) / robot.config.fps
        finally:
            if video is not None:
                video.close()

        result = _collect_episode_result(robot, ep, start_xy, first_success_s)
        results.append(result)
        print(_format_episode_line(result, num_episodes))

    return results


def _evaluate_policy(
    robot: YAMSim,
    policy_path: str,
    num_episodes: int,
    duration_s: float,
    device: torch.device,
    task: str,
    video_dir: Path | None = None,
    display_data: bool = False,
    temporal_ensemble_coeff: float | None = None,
    n_action_steps: int | None = None,
) -> tuple[list[EpisodeResult], str]:
    from lerobot.common.control_utils import predict_action
    from lerobot.utils.constants import OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    task_name = robot.config.task_name
    policy, preprocessor, postprocessor, policy_type = _load_policy(
        policy_path,
        device,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
        n_action_steps=n_action_steps,
    )
    obs_features = hw_to_dataset_features(robot.observation_features, OBS_STR)
    log_rerun = _get_rerun_logger(display_data)

    steps = round(duration_s * robot.config.fps)
    results: list[EpisodeResult] = []

    for ep in range(num_episodes):
        robot.reset()
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

        start_xy = _primary_cube_xy(robot)
        first_success_s: float | None = None
        video = VideoWriter(robot, video_dir / f"episode_{ep:02d}.mp4", robot.config.fps) if video_dir else None

        try:
            for step in range(steps):
                queue = getattr(policy, "_action_queue", None)
                can_pop_queued = (
                    not display_data
                    and queue is not None
                    and len(queue) > 0
                    and getattr(policy.config, "temporal_ensemble_coeff", None) is None
                )
                if can_pop_queued:
                    with torch.inference_mode():
                        action_tensor = postprocessor(policy.select_action({}))
                else:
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
                if log_rerun is not None and not can_pop_queued:
                    log_rerun(observation=obs, action=action)
                if first_success_s is None and is_episode_successful(robot.model, robot.data, task_name):
                    first_success_s = (step + 1) / robot.config.fps
        finally:
            if video is not None:
                video.close()

        result = _collect_episode_result(robot, ep, start_xy, first_success_s)
        results.append(result)
        print(_format_episode_line(result, num_episodes))

    return results, policy_type


def _get_rerun_logger(display_data: bool) -> Any | None:
    if not display_data:
        return None
    from lerobot.utils.rerun_visualization import log_rerun_data

    return log_rerun_data


def _summarize_by_scenario(results: list[EpisodeResult]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[EpisodeResult]] = {}
    for item in results:
        if item.scenario_tag:
            grouped.setdefault(item.scenario_tag, []).append(item)
    summary: dict[str, dict[str, Any]] = {}
    for tag in sorted(grouped):
        items = grouped[tag]
        ok = sum(int(r.success) for r in items)
        summary[tag] = {
            "successes": ok,
            "total": len(items),
            "success_rate": round(ok / len(items), 4),
        }
    return summary


def _write_results_json(
    path: Path,
    *,
    mode: str,
    task_name: str,
    policy: str | None,
    policy_type: str | None,
    seed: int,
    duration_s: float,
    results: list[EpisodeResult],
    temporal_ensemble_coeff: float | None = None,
    n_action_steps: int | None = None,
    include_wrist_cam: bool = True,
    domain_randomization: bool = False,
    swap_disks: bool = False,
    stress_test: str | None = None,
) -> None:
    successes = sum(int(r.success) for r in results)
    mean_err = float(np.mean([r.final_error_m for r in results])) if results else 0.0
    yaw_errors = [r.final_yaw_error_deg for r in results if r.final_yaw_error_deg is not None]
    payload: dict[str, Any] = {
        "mode": mode,
        "task_name": task_name,
        "policy": policy,
        "policy_type": policy_type,
        "include_wrist_cam": include_wrist_cam,
        "domain_randomization": domain_randomization,
        "swap_disks": swap_disks,
        "stress_test": stress_test,
        "temporal_ensemble_coeff": temporal_ensemble_coeff,
        "n_action_steps": n_action_steps,
        "seed": seed,
        "duration_s": duration_s,
        "num_episodes": len(results),
        "successes": successes,
        "success_rate": round(successes / max(1, len(results)), 4),
        "mean_error_m": round(mean_err, 4),
        "mean_distance_to_disk_m": round(mean_err, 4),
        "episodes": [r.to_dict() for r in results],
    }
    if yaw_errors:
        payload["mean_yaw_error_deg"] = round(float(np.mean(yaw_errors)), 2)

    heights = [r.tower_height for r in results if r.tower_height is not None]
    if heights:
        payload["mean_tower_height"] = round(float(np.mean(heights)), 2)
        payload["tower_ge_1"] = sum(h >= 1 for h in heights)
        payload["tower_ge_2"] = sum(h >= 2 for h in heights)
        payload["tower_ge_3"] = sum(h >= 3 for h in heights)

    red_heights = [r.red_tower_height for r in results if r.red_tower_height is not None]
    green_heights = [r.green_tower_height for r in results if r.green_tower_height is not None]
    if red_heights and green_heights:
        payload["mean_red_tower_height"] = round(float(np.mean(red_heights)), 2)
        payload["mean_green_tower_height"] = round(float(np.mean(green_heights)), 2)
        payload["red_tower_complete"] = sum(h >= 3 for h in red_heights)
        payload["green_tower_complete"] = sum(h >= 3 for h in green_heights)

    by_scenario = _summarize_by_scenario(results)
    if by_scenario:
        payload["by_scenario"] = by_scenario

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch evaluation on YAMSim tasks.")
    parser.add_argument("--mode", choices=("expert", "policy"), default="expert")
    parser.add_argument("--task-name", choices=SUPPORTED_TASKS, default="pick_cube")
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
    parser.add_argument("--task", type=str, default=None, help="Language task override")
    parser.add_argument(
        "--no-wrist-cam",
        action="store_true",
        help="Disable wrist camera in observations (for front-only ablation models).",
    )
    parser.add_argument(
        "--domain-randomization",
        action="store_true",
        help="Enable visual and physical Domain Randomization on every reset.",
    )
    parser.add_argument(
        "--swap-disks",
        action="store_true",
        help="Swap target_red and target_green disk positions (sort_stack shortcut test).",
    )
    parser.add_argument(
        "--stress-test",
        choices=SUPPORTED_STRESS_TESTS,
        default=None,
        help="Apply a controlled OOD stress-test preset outside the training DR range.",
    )
    parser.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="Override ACT temporal_ensemble_coeff at inference time (sets n_action_steps=1).",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Override policy n_action_steps at inference time (e.g. 25 or 50 for faster replanning).",
    )
    parser.add_argument("--video-dir", type=Path, default=None, help="Save front-camera MP4 per episode")
    parser.add_argument("--results", type=Path, default=None, help="Save JSON summary to this path")
    parser.add_argument("--display-data", action="store_true", help="Stream cameras and actions to Rerun")
    return parser.parse_args()


def main() -> None:
    from lerobot.utils.utils import init_logging

    args = _parse_args()
    init_logging()
    task_name = validate_task_name(args.task_name)
    task_prompt = args.task or default_task_description(task_name)
    include_wrist_cam = not args.no_wrist_cam
    device = pick_device(args.device)

    if args.video_dir is not None:
        args.video_dir.mkdir(parents=True, exist_ok=True)

    if args.display_data:
        from lerobot.utils.rerun_visualization import init_rerun

        init_rerun(session_name=f"yam_eval_{task_name}")

    robot = YAMSim(
        YAMSimConfig(
            task_name=task_name,
            fps=args.fps,
            seed=args.seed,
            include_wrist_cam=include_wrist_cam,
            domain_randomization=args.domain_randomization,
            swap_disks=args.swap_disks,
            stress_test=args.stress_test,
        )
    )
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
                task=task_prompt,
                video_dir=args.video_dir,
                display_data=args.display_data,
                temporal_ensemble_coeff=args.temporal_ensemble_coeff,
                n_action_steps=args.n_action_steps,
            )
    finally:
        robot.disconnect()
        if args.display_data:
            from lerobot.utils.rerun_visualization import shutdown_rerun

            shutdown_rerun()

    successes = sum(int(r.success) for r in results)
    rate = 100.0 * successes / max(1, len(results))
    mean_cm = float(np.mean([r.final_error_m for r in results])) * 100.0 if results else 0.0
    yaw_errors = [r.final_yaw_error_deg for r in results if r.final_yaw_error_deg is not None]
    yaw_summary = f" | mean yaw={float(np.mean(yaw_errors)):.2f}°" if yaw_errors else ""
    heights = [r.tower_height for r in results if r.tower_height is not None]
    tower_summary = (
        f" | tower >=1:{sum(h >= 1 for h in heights)} >=2:{sum(h >= 2 for h in heights)} "
        f">=3:{sum(h >= 3 for h in heights)} (mean {float(np.mean(heights)):.2f})"
        if heights
        else ""
    )
    print(
        f"\nResult ({task_name}): {successes}/{len(results)} ({rate:.1f}%) | "
        f"mean err={mean_cm:.2f} cm{yaw_summary}{tower_summary}"
    )
    red_heights = [r.red_tower_height for r in results if r.red_tower_height is not None]
    green_heights = [r.green_tower_height for r in results if r.green_tower_height is not None]
    if red_heights and green_heights:
        print(
            f"  red tower complete: {sum(h >= 3 for h in red_heights)}/{len(red_heights)} "
            f"(mean {float(np.mean(red_heights)):.2f}/3) | "
            f"green tower complete: {sum(h >= 3 for h in green_heights)}/{len(green_heights)} "
            f"(mean {float(np.mean(green_heights)):.2f}/3) | "
            f"mean progress {float(np.mean(heights)):.2f}/6"
        )
    by_scenario = _summarize_by_scenario(results)
    for tag, stats in by_scenario.items():
        print(
            f"  {tag:10s}: {stats['successes']}/{stats['total']} "
            f"({stats['success_rate'] * 100:.1f}%)"
        )

    if args.results is not None:
        _write_results_json(
            args.results,
            mode=args.mode,
            task_name=task_name,
            policy=args.policy_path,
            policy_type=policy_type,
            seed=args.seed,
            duration_s=args.duration,
            results=results,
            temporal_ensemble_coeff=args.temporal_ensemble_coeff,
            n_action_steps=args.n_action_steps,
            include_wrist_cam=include_wrist_cam,
            domain_randomization=args.domain_randomization,
            swap_disks=args.swap_disks,
            stress_test=args.stress_test,
        )
        print(f"Saved JSON summary: {args.results}")


if __name__ == "__main__":
    main()

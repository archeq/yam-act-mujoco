"""Batch evaluation of a trained LeRobot policy or the scripted expert on YAMSim.

Usage:
    # Evaluate the scripted expert on 20 random episodes:
    uv run python -m yam_sim.eval_batch --mode=expert --num-episodes=20 --seed=0

    # Evaluate a trained ACT checkpoint on 20 random episodes:
    uv run python -m yam_sim.eval_batch --mode=policy --policy-path=outputs/train/.../pretrained_model --num-episodes=20
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from yam_sim.expert import Expert
from yam_sim.robot import YAMSim, YAMSimConfig, q_to_dict
from yam_sim.task import TASK_DESCRIPTION, cube_to_target_distance, is_episode_successful


def _evaluate_expert(robot: YAMSim, num_episodes: int) -> tuple[int, list[float]]:
    expert = Expert(robot.model, robot.config.fps)
    successes = 0
    distances: list[float] = []

    for ep in range(1, num_episodes + 1):
        robot.reset()
        for q_target in expert.plan_trajectory(robot.data):
            robot.send_action(q_to_dict(q_target))
        ok = is_episode_successful(robot.model, robot.data)
        dist = cube_to_target_distance(robot.model, robot.data)
        successes += int(ok)
        distances.append(dist)
        print(f"Episode {ep:02d}/{num_episodes}: {'OK  ' if ok else 'FAIL'} | dist={dist * 100:.2f} cm")

    return successes, distances


def _evaluate_policy(
    robot: YAMSim,
    policy_path: Path,
    num_episodes: int,
    duration_s: float,
    device: str,
) -> tuple[int, list[float]]:
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.utils import build_inference_frame, make_robot_action
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import hw_to_dataset_features

    ds_features = {
        **hw_to_dataset_features(robot.action_features, ACTION, use_video=True),
        **hw_to_dataset_features(robot.observation_features, OBS_STR, use_video=True),
    }

    policy = ACTPolicy.from_pretrained(str(policy_path))
    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(policy_path),
    )

    steps = round(duration_s * robot.config.fps)
    successes = 0
    distances: list[float] = []

    for ep in range(1, num_episodes + 1):
        robot.reset()
        policy.reset()
        for _ in range(steps):
            obs = robot.get_observation()
            frame = build_inference_frame(
                observation=obs,
                ds_features=ds_features,
                device=torch.device(device),
                task=TASK_DESCRIPTION,
                robot_type=robot.name,
            )
            batch = preprocessor(frame)
            with torch.inference_mode():
                action_tensor = policy.select_action(batch)
            action_tensor = postprocessor(action_tensor)
            action = make_robot_action(action_tensor, ds_features)
            robot.send_action(action)

        ok = is_episode_successful(robot.model, robot.data)
        dist = cube_to_target_distance(robot.model, robot.data)
        successes += int(ok)
        distances.append(dist)
        print(f"Episode {ep:02d}/{num_episodes}: {'OK  ' if ok else 'FAIL'} | dist={dist * 100:.2f} cm")

    return successes, distances


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch evaluation on YAMSim pick-and-place.")
    parser.add_argument("--mode", choices=("expert", "policy"), default="expert")
    parser.add_argument("--policy-path", type=Path, default=None)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    robot = YAMSim(YAMSimConfig(fps=args.fps, seed=args.seed))
    robot.connect()
    try:
        if args.mode == "expert":
            successes, distances = _evaluate_expert(robot, args.num_episodes)
        else:
            if args.policy_path is None:
                raise SystemExit("--policy-path is required when --mode=policy")
            successes, distances = _evaluate_policy(
                robot, args.policy_path, args.num_episodes, args.duration, args.device
            )
    finally:
        robot.disconnect()

    rate = 100.0 * successes / max(1, args.num_episodes)
    mean_cm = float(np.mean(distances)) * 100.0 if distances else 0.0
    print(f"\nResult: {successes}/{args.num_episodes} ({rate:.1f}%) | mean dist={mean_cm:.2f} cm")


if __name__ == "__main__":
    main()

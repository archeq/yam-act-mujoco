"""Unit and integration tests for yam_sim."""

from pathlib import Path
import json

import mujoco
import numpy as np
import pytest

from yam_sim.eval_batch import (
    EpisodeResult,
    _evaluate_expert,
    _write_results_json,
    pick_device,
)
from yam_sim.expert import Expert
from yam_sim.robot import (
    ACTUATORS,
    CUBE_POS_MAX,
    CUBE_POS_MIN,
    DEFAULT_SCENE,
    YAMSim,
    YAMSimConfig,
    clip_q,
    convert_q_radians_to_scaled,
    convert_q_scaled_to_radians,
    q_start_array,
    q_to_dict,
)
from yam_sim.task import is_episode_successful
from yam_sim.teleop import YAMKeyboardConfig, YAMKeyboardTeleop, _use_evdev


@pytest.fixture(scope="module")
def yam_model() -> mujoco.MjModel:
    if not DEFAULT_SCENE.is_file():
        pytest.skip("YAM scene not fetched; run scripts/fetch_model.py first.")
    return mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))


def test_clip_q_bounds_and_immutability() -> None:
    original = np.array([-150.0, 200.0, 0.0, 50.0, -50.0, 100.0, -25.0])
    snapshot = original.copy()

    clipped = clip_q(original)

    assert np.array_equal(original, snapshot), "clip_q must not mutate input"
    assert np.all(clipped[:6] >= -100.0) and np.all(clipped[:6] <= 100.0)
    assert clipped[-1] == 0.0
    assert clip_q(np.array([0, 0, 0, 0, 0, 0, 150.0]))[-1] == 100.0


def test_q_scaling_roundtrip(yam_model: mujoco.MjModel) -> None:
    q_scaled = q_start_array()
    snapshot = q_scaled.copy()

    q_rad = convert_q_scaled_to_radians(yam_model, q_scaled)
    q_back = convert_q_radians_to_scaled(yam_model, q_rad)

    assert np.array_equal(q_scaled, snapshot)
    assert np.allclose(q_back, q_scaled, atol=1e-6)


def test_q_to_dict_keys() -> None:
    d = q_to_dict(q_start_array())
    assert list(d.keys()) == [f"{name}.pos" for name in ACTUATORS]


def test_yam_sim_connect_reset_and_observations() -> None:
    robot = YAMSim(YAMSimConfig(width=64, height=64, fps=30, seed=123))
    robot.connect()
    try:
        assert robot.is_connected
        assert robot.is_calibrated

        # Both coupled fingers must start identically open.
        left_q = robot.data.qpos[robot.finger_qposadr[0]]
        right_q = robot.data.qpos[robot.finger_qposadr[1]]
        assert np.isclose(left_q, right_q, atol=1e-6)
        assert np.isclose(left_q, 0.0475, atol=1e-4)

        cube_xy = robot.data.body("cube").xpos[:2]
        assert CUBE_POS_MIN[0] <= cube_xy[0] <= CUBE_POS_MAX[0]
        assert CUBE_POS_MIN[1] <= cube_xy[1] <= CUBE_POS_MAX[1]

        obs = robot.get_observation()
        for cam in ("front", "wrist"):
            img = obs[cam]
            assert isinstance(img, np.ndarray)
            assert img.shape == (64, 64, 3)
            assert img.dtype == np.uint8
            assert float(img.std()) > 5.0, f"Camera {cam} image appears blank"

        sent = robot.send_action(q_to_dict(q_start_array()))
        assert len(sent) == len(ACTUATORS)
    finally:
        robot.disconnect()
        assert not robot.is_connected


def test_yam_sim_missing_scene_raises() -> None:
    robot = YAMSim(YAMSimConfig(scene_path=str(Path("nonexistent_scene.xml"))))
    with pytest.raises(FileNotFoundError):
        robot.connect()


def test_teleop_action_features() -> None:
    teleop = YAMKeyboardTeleop(YAMKeyboardConfig())
    features = teleop.action_features
    assert features["shape"] == (len(ACTUATORS),)
    assert len(features["names"]) == len(ACTUATORS)


def test_expert_succeeds_across_seeded_episodes() -> None:
    robot = YAMSim(YAMSimConfig(width=64, height=64, fps=30, seed=7))
    robot.connect()
    try:
        expert = Expert(robot.model, fps=30)
        successes = 0
        trials = 5
        for _ in range(trials):
            robot.reset()
            trajectory = expert.plan_trajectory(robot.data)
            assert trajectory.ndim == 2 and trajectory.shape[1] == len(ACTUATORS)
            assert np.all(np.isfinite(trajectory))

            for q_target in trajectory:
                robot.send_action(q_to_dict(q_target))
            successes += int(is_episode_successful(robot.model, robot.data))

        assert successes == trials, f"Expected 5/5 expert successes, got {successes}/{trials}"
    finally:
        robot.disconnect()


def test_use_evdev_respects_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YAM_KEYBOARD_BACKEND", "evdev")
    assert _use_evdev() is True

    monkeypatch.setenv("YAM_KEYBOARD_BACKEND", "pynput")
    assert _use_evdev() is False


def test_pick_device_explicit_and_auto() -> None:
    assert pick_device("cpu").type == "cpu"
    assert pick_device(None).type in ("cuda", "mps", "cpu")


def test_eval_batch_expert_video_and_json_report(tmp_path: Path) -> None:
    if not DEFAULT_SCENE.is_file():
        pytest.skip("YAM scene not fetched; run scripts/fetch_model.py first.")

    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    results_path = tmp_path / "results.json"

    robot = YAMSim(YAMSimConfig(width=64, height=64, fps=30, seed=42))
    robot.connect()
    try:
        results = _evaluate_expert(robot, num_episodes=1, video_dir=video_dir)
    finally:
        robot.disconnect()

    assert len(results) == 1
    assert isinstance(results[0], EpisodeResult)
    assert results[0].success is True
    assert results[0].first_on_disk_s is not None
    mp4_file = video_dir / "episode_00.mp4"
    assert mp4_file.is_file() and mp4_file.stat().st_size > 0

    _write_results_json(
        results_path,
        mode="expert",
        policy=None,
        policy_type=None,
        seed=42,
        duration_s=10.0,
        results=results,
    )
    saved = json.loads(results_path.read_text())
    assert saved["mode"] == "expert"
    assert saved["successes"] == 1
    assert saved["success_rate"] == 1.0
    assert "final_cube_z_m" in saved["episodes"][0]
    assert "final_gripper_pos" in saved["episodes"][0]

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
from yam_sim.record_auto import apply_dart_perturbation, step_dart_noise
from yam_sim.robot import (
    ACTUATORS,
    ARM_JOINTS,
    CUBE_POS_MAX,
    CUBE_POS_MIN,
    DEFAULT_SCENE,
    SORT_STACK_DISK_CLEARANCE,
    SORT_STACK_MIN_SEPARATION,
    SORT_STACK_POS_MAX,
    SORT_STACK_POS_MIN,
    SUPPORTED_STRESS_TESTS,
    YAMSim,
    YAMSimConfig,
    clip_q,
    convert_q_radians_to_scaled,
    convert_q_scaled_to_radians,
    q_start_array,
    q_to_dict,
)
from yam_sim.task import (
    TASK_CUBE_BODIES,
    adaptive_scenario_tag,
    fold_cube_yaw,
    is_episode_successful,
    yaw_alignment_error_deg,
)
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
        task_name="pick_cube",
        policy=None,
        policy_type=None,
        seed=42,
        duration_s=10.0,
        results=results,
    )
    saved = json.loads(results_path.read_text())
    assert saved["mode"] == "expert"
    assert saved["task_name"] == "pick_cube"
    assert saved["successes"] == 1
    assert saved["success_rate"] == 1.0
    assert "final_cube_z_m" in saved["episodes"][0]
    assert "final_gripper_pos" in saved["episodes"][0]


def test_fold_cube_yaw_and_alignment_symmetry() -> None:
    assert np.isclose(fold_cube_yaw(0.0), 0.0, atol=1e-9)
    assert np.isclose(fold_cube_yaw(np.pi / 2.0), 0.0, atol=1e-9)
    assert np.isclose(fold_cube_yaw(-np.pi), 0.0, atol=1e-9)
    for angle in np.linspace(-np.pi, np.pi, 37):
        folded = fold_cube_yaw(float(angle))
        assert -np.pi / 4.0 - 1e-9 <= folded <= np.pi / 4.0 + 1e-9

    assert yaw_alignment_error_deg(0.2, 0.2 + np.pi / 2.0) < 1e-6
    assert np.isclose(yaw_alignment_error_deg(0.0, np.pi / 4.0), 45.0, atol=1e-5)


def test_yam_sim_front_only_camera_ablation() -> None:
    robot = YAMSim(
        YAMSimConfig(task_name="stack_cubes", width=64, height=64, include_wrist_cam=False, seed=1)
    )
    robot.connect()
    try:
        obs = robot.get_observation()
        assert "front" in obs
        assert "wrist" not in obs
        assert "wrist" not in robot.observation_features
    finally:
        robot.disconnect()


@pytest.mark.parametrize(
    "task_name", ["stack_cubes", "stack_cubes_3", "stack_red_3", "adaptive_stack", "sort_stack"]
)
def test_stacking_expert_succeeds_with_random_yaw(task_name: str) -> None:
    robot = YAMSim(YAMSimConfig(task_name=task_name, width=64, height=64, fps=30, seed=11))
    robot.connect()
    try:
        expert = Expert(robot.model, fps=30, task_name=task_name)
        trials = 5 if task_name == "adaptive_stack" else 3
        successes = 0
        for _ in range(trials):
            robot.reset()
            trajectory = expert.plan_trajectory(robot.data)
            assert trajectory.ndim == 2 and trajectory.shape[1] == len(ACTUATORS)
            assert np.all(np.isfinite(trajectory))
            for q_target in trajectory:
                robot.send_action(q_to_dict(q_target))
            successes += int(is_episode_successful(robot.model, robot.data, task_name))

        assert successes == trials, f"Expected {trials}/{trials} successes on {task_name}, got {successes}"
    finally:
        robot.disconnect()


def test_sort_stack_reset_spawns_separated_cubes_clear_of_disks() -> None:
    robot = YAMSim(YAMSimConfig(task_name="sort_stack", width=32, height=32, seed=3))
    robot.connect()
    try:
        disks = np.array(
            [robot.model.geom(name).pos[:2] for name in ("target_red", "target_green")]
        )
        cube_names = TASK_CUBE_BODIES["sort_stack"]
        assert len(cube_names) == 6
        for _ in range(200):
            robot.reset()
            xy = np.array([robot.data.body(name).xpos[:2] for name in cube_names])
            assert np.all(xy >= np.array(SORT_STACK_POS_MIN) - 1e-9)
            assert np.all(xy <= np.array(SORT_STACK_POS_MAX) + 1e-9)
            pairwise = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
            assert np.min(pairwise[np.triu_indices(6, k=1)]) >= SORT_STACK_MIN_SEPARATION - 1e-9
            to_disks = np.linalg.norm(xy[:, None, :] - disks[None, :, :], axis=-1)
            assert np.min(to_disks) >= SORT_STACK_DISK_CLEARANCE - 1e-9
    finally:
        robot.disconnect()


def test_adaptive_stack_covers_all_five_modes() -> None:
    robot = YAMSim(YAMSimConfig(task_name="adaptive_stack", width=64, height=64, seed=0))
    robot.connect()
    try:
        seen: set[str] = set()
        for _ in range(40):
            robot.reset()
            seen.add(adaptive_scenario_tag(robot.model, robot.data))
        assert seen == {"disk_n1", "disk_n2", "disk_n3", "nodisk_n2", "nodisk_n3"}
    finally:
        robot.disconnect()


def test_dart_noise_and_perturbation_immutability() -> None:
    rng = np.random.default_rng(123)
    zero = np.zeros(len(ARM_JOINTS), dtype=np.float64)
    assert np.all(step_dart_noise(zero, rng, noise_std=0.0, ar_coeff=0.7) == 0.0)

    prev = np.ones(len(ARM_JOINTS), dtype=np.float64)
    prev_snapshot = prev.copy()
    nxt = step_dart_noise(prev, rng, noise_std=0.8, ar_coeff=0.7)
    assert np.array_equal(prev, prev_snapshot), "step_dart_noise must not mutate prev_noise"
    assert nxt.shape == (len(ARM_JOINTS),)
    assert np.all(np.isfinite(nxt))

    q_clean = np.array([99.5, -99.5, 0.0, 10.0, -10.0, 5.0, 42.0], dtype=np.float64)
    q_snapshot = q_clean.copy()
    noise = np.array([5.0, -5.0, 1.0, -1.0, 0.5, -0.5], dtype=np.float64)
    perturbed = apply_dart_perturbation(q_clean, noise)

    assert np.array_equal(q_clean, q_snapshot), "apply_dart_perturbation must not mutate q_clean"
    assert perturbed[0] == 100.0 and perturbed[1] == -100.0
    assert perturbed[-1] == 42.0, "DART noise must leave gripper untouched"


def test_adaptive_stack_weighted_modes_oversamples_three_cube_scenarios() -> None:
    robot = YAMSim(
        YAMSimConfig(
            task_name="adaptive_stack",
            width=64,
            height=64,
            weighted_modes=True,
            seed=42,
        )
    )
    robot.connect()
    try:
        counts: dict[str, int] = {}
        trials = 120
        for _ in range(trials):
            robot.reset()
            tag = adaptive_scenario_tag(robot.model, robot.data)
            counts[tag] = counts.get(tag, 0) + 1

        three_cube = counts.get("nodisk_n3", 0) + counts.get("disk_n3", 0)
        assert three_cube > trials * 0.45, f"Expected >45% 3-cube episodes, got {counts}"
        assert counts.get("nodisk_n3", 0) > counts.get("disk_n1", 0), f"Unexpected weights: {counts}"
    finally:
        robot.disconnect()


def test_domain_randomization_varies_without_drift_and_expert_succeeds() -> None:
    robot = YAMSim(
        YAMSimConfig(
            task_name="adaptive_stack",
            width=64,
            height=64,
            fps=30,
            domain_randomization=True,
            seed=9,
        )
    )
    robot.connect()
    try:
        cam_positions = []
        cube_masses = []
        expert = Expert(robot.model, fps=30, task_name="adaptive_stack")
        successes = 0
        trials = 5
        for _ in range(trials):
            robot.reset()
            cam_positions.append(robot.model.cam_pos[robot._dr_front_cam_id].copy())
            cube_masses.append(robot.model.body_mass[robot._dr_cube_body_ids[0]])

            # Verify camera jitter stays bounded around nominal (no cumulative drift).
            delta = np.abs(robot.model.cam_pos[robot._dr_front_cam_id] - robot._nom_cam_pos)
            assert np.all(delta <= 0.015 + 1e-9)

            trajectory = expert.plan_trajectory(robot.data)
            for q_target in trajectory:
                robot.send_action(q_to_dict(q_target))
            successes += int(is_episode_successful(robot.model, robot.data, "adaptive_stack"))

        assert not np.allclose(cam_positions[0], cam_positions[1])
        assert not np.isclose(cube_masses[0], cube_masses[1])
        assert successes == trials, f"Expected {trials}/{trials} DR successes, got {successes}"
    finally:
        robot.disconnect()

    # Verify DR uses an independent RNG stream so seeded A/B evals share identical object layouts.
    base = YAMSim(YAMSimConfig(task_name="adaptive_stack", width=64, height=64, seed=1000))
    dr = YAMSim(
        YAMSimConfig(
            task_name="adaptive_stack",
            width=64,
            height=64,
            seed=1000,
            domain_randomization=True,
        )
    )
    base.connect()
    dr.connect()
    try:
        for _ in range(5):
            base.reset()
            dr.reset()
            assert adaptive_scenario_tag(base.model, base.data) == adaptive_scenario_tag(
                dr.model, dr.data
            )
            assert np.allclose(
                base.data.qpos[base.obs_qposadr], dr.data.qpos[dr.obs_qposadr], atol=1e-9
            )
            for name in ("cube_red_1", "cube_red_2", "cube_red_3"):
                assert np.allclose(base.data.body(name).xpos, dr.data.body(name).xpos, atol=1e-9)
    finally:
        base.disconnect()
        dr.disconnect()


def test_sort_stack_swap_disks_preserves_cube_layout_and_expert_solves() -> None:
    normal = YAMSim(YAMSimConfig(task_name="sort_stack", width=64, height=64, seed=1000))
    swapped = YAMSim(
        YAMSimConfig(task_name="sort_stack", width=64, height=64, seed=1000, swap_disks=True)
    )
    normal.connect()
    swapped.connect()
    try:
        assert np.allclose(
            swapped.model.geom("target_red").pos[:2],
            normal.model.geom("target_green").pos[:2],
        )
        assert np.allclose(
            swapped.model.geom("target_green").pos[:2],
            normal.model.geom("target_red").pos[:2],
        )
        # Paired cube layouts stay identical for the same seed.
        for name in TASK_CUBE_BODIES["sort_stack"]:
            assert np.allclose(
                normal.data.body(name).xpos, swapped.data.body(name).xpos, atol=1e-9
            )

        expert = Expert(swapped.model, fps=30, task_name="sort_stack")
        for q_target in expert.plan_trajectory(swapped.data):
            swapped.send_action(q_to_dict(q_target))
        assert is_episode_successful(swapped.model, swapped.data, "sort_stack")
    finally:
        normal.disconnect()
        swapped.disconnect()

    with pytest.raises(ValueError, match="sort_stack"):
        YAMSim(YAMSimConfig(task_name="adaptive_stack", swap_disks=True))


@pytest.mark.parametrize("preset", SUPPORTED_STRESS_TESTS)
def test_stress_test_presets_apply_cleanly_without_changing_cube_layout(preset: str) -> None:
    base = YAMSim(YAMSimConfig(task_name="adaptive_stack", width=64, height=64, seed=1000))
    ood = YAMSim(
        YAMSimConfig(
            task_name="adaptive_stack", width=64, height=64, seed=1000, stress_test=preset
        )
    )
    base.connect()
    ood.connect()
    try:
        for name in TASK_CUBE_BODIES["adaptive_stack"]:
            assert np.allclose(base.data.body(name).xpos, ood.data.body(name).xpos, atol=1e-9)
        base_obs = base.get_observation()
        ood_obs = ood.get_observation()
        assert ood_obs["front"].shape == (64, 64, 3)

        if preset.startswith("light_"):
            mean_diff = float(
                np.mean(
                    np.abs(
                        ood_obs["front"].astype(np.float32)
                        - base_obs["front"].astype(np.float32)
                    )
                )
            )
            assert mean_diff > 5.0, f"{preset} should visibly alter rendered observations"
            if preset == "light_side":
                # Directional ray from light_pos must aim toward the workspace (negative X/Y/Z).
                assert np.all(ood.model.light_dir[0] < 0.0)
        elif preset == "cam_shift_ood":
            delta = np.abs(ood.model.cam_pos[ood._dr_front_cam_id] - ood._nom_cam_pos)
            assert np.all(delta >= 0.022 - 1e-9) and np.all(delta <= 0.035 + 1e-9)
            first_cam = ood.model.cam_pos[ood._dr_front_cam_id].copy()
            ood.reset()
            delta2 = np.abs(ood.model.cam_pos[ood._dr_front_cam_id] - ood._nom_cam_pos)
            assert np.all(delta2 >= 0.022 - 1e-9) and np.all(delta2 <= 0.035 + 1e-9)
            assert not np.allclose(first_cam, ood.model.cam_pos[ood._dr_front_cam_id])
        elif preset == "physics_ood":
            for idx, (body_id, geom_id) in enumerate(
                zip(ood._dr_cube_body_ids, ood._dr_cube_geom_ids, strict=True)
            ):
                assert np.isclose(ood.model.body_mass[body_id], ood._nom_cube_mass[idx] * 2.2)
                assert np.allclose(
                    ood.model.body_inertia[body_id], ood._nom_cube_inertia[idx] * 2.2
                )
                assert np.isclose(
                    ood.model.geom_friction[geom_id, 0], ood._nom_cube_friction[idx, 0] * 0.50
                )
            # Confirm mj_setConst updated derived inverse mass weight.
            cube0_id = ood._dr_cube_body_ids[0]
            assert np.isclose(
                ood.model.body_invweight0[cube0_id, 0],
                base.model.body_invweight0[cube0_id, 0] / 2.2,
                rtol=1e-4,
            )
    finally:
        base.disconnect()
        ood.disconnect()


def test_invalid_stress_test_and_results_json_metadata(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="stress_test"):
        YAMSim(YAMSimConfig(task_name="adaptive_stack", stress_test="nonexistent"))

    results_path = tmp_path / "results.json"
    _write_results_json(
        results_path,
        mode="policy",
        task_name="sort_stack",
        policy="dummy",
        policy_type="act",
        seed=1000,
        duration_s=55.0,
        results=[],
        swap_disks=True,
        stress_test="light_side",
    )
    saved = json.loads(results_path.read_text())
    assert saved["swap_disks"] is True
    assert saved["stress_test"] == "light_side"


def test_sort_stack_random_swap_disks_and_broad_light_dr() -> None:
    robot = YAMSim(
        YAMSimConfig(
            task_name="sort_stack",
            width=64,
            height=64,
            fps=30,
            seed=7,
            domain_randomization=True,
            broad_light_dr=True,
            random_swap_disks=True,
        )
    )
    robot.connect()
    try:
        seen_signs: set[int] = set()
        saw_headlight_change = False
        saw_rgb_tint = False
        for _ in range(20):
            robot.reset()
            red_y = float(robot.model.geom("target_red").pos[1])
            green_y = float(robot.model.geom("target_green").pos[1])
            assert np.isclose(red_y, -green_y, atol=1e-6)
            seen_signs.add(int(np.sign(red_y)))
            if not np.allclose(robot.model.vis.headlight.diffuse, robot._nom_headlight_diffuse):
                saw_headlight_change = True
            diff_rgb = robot.model.light_diffuse[0]
            if float(np.max(diff_rgb) - np.min(diff_rgb)) > 0.01:
                saw_rgb_tint = True
        assert seen_signs == {-1, 1}, "random_swap_disks must visit both disk placements"
        assert saw_headlight_change, "broad_light_dr must vary headlight diffuse"
        assert saw_rgb_tint, "broad_light_dr must apply non-uniform RGB tint"
        assert robot.get_observation()["front"].shape == (64, 64, 3)

        # Verify expert solves at least one episode with broad lighting DR + random disk swap.
        expert = Expert(robot.model, fps=30, task_name="sort_stack")
        for q_target in expert.plan_trajectory(robot.data):
            robot.send_action(q_to_dict(q_target))
        assert is_episode_successful(robot.model, robot.data, "sort_stack")
    finally:
        robot.disconnect()

    with pytest.raises(ValueError, match="mutually exclusive"):
        YAMSim(YAMSimConfig(task_name="sort_stack", swap_disks=True, random_swap_disks=True))
    with pytest.raises(ValueError, match="domain_randomization"):
        YAMSim(YAMSimConfig(task_name="sort_stack", broad_light_dr=True))

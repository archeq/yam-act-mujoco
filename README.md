# yam-act-mujoco

MuJoCo and LeRobot visuomotor manipulation pipeline for the 6-DoF **I2RT YAM** arm equipped with a `linear_4310` parallel gripper and a wrist-mounted Intel RealSense D405 camera.

The repository implements five progressively harder cube-stacking tasks, a differential-IK demonstration generator built on `mink`, visual and physical Domain Randomization, DART with correlated AR(1) action noise, out-of-distribution stress tests, and counterfactual shortcut checks for Action Chunking with Transformers policies.

![YAM sort_stack final scene](docs/figures/fig_hero_sort_stack.png)

## System Overview

The trained ACT policy controls the arm directly from two `128x128` RGB cameras and 7 normalized joint positions at 30 Hz, predicting a 100-step action chunk covering 3.33 s per forward pass. Inverse kinematics is used only inside `yam_sim/expert.py` to generate training demonstrations; the deployed policy has no access to object coordinates or kinematics.

![Dual 128x128 camera input](docs/figures/fig_setup_cams.png)

Core components:

- `yam_sim/robot.py`: LeRobot `Robot` wrapper around MuJoCo with dual-camera rendering, decoupled `dr_rng` and `stress_rng` seeds for paired evaluations, Domain Randomization across lighting, camera pose, colors, mass/inertia via `mj_setConst`, and sliding friction, plus `--swap-disks` and 5 controlled OOD stress presets.
- `yam_sim/expert.py`: Differential-IK scripted expert using `mink` and `daqp`, with 90-degree square yaw folding to `[-45, +45]` deg and deterministic ordering to eliminate demonstration multimodality.
- `yam_sim/record_auto.py`: Automated LeRobot dataset recorder with optional DART AR(1) disturbance injection, where correlated noise perturbs executed arm commands while clean corrective expert targets are saved.
- `yam_sim/eval_batch.py`: Reproducible batch evaluator producing JSON metrics, per-episode XY and yaw errors, and MP4 rollout videos. Supports `n_action_steps` override, temporal ensembling, wrist-camera ablation, DR, `--swap-disks`, and OOD presets.
- `yam_sim/teleop.py`: Manual keyboard teleoperation with an `evdev` fallback for Linux Wayland sessions.

## Task Progression and Results

All evaluations use a fixed layout seed of `seed=1000` so Clean, DR, and OOD runs share identical initial cube poses. Policies use LeRobot ACT with 51.6M parameters, a ResNet18 backbone with 2D sinusoidal positional encoding, a 4-layer Transformer encoder, a 1-layer decoder, `chunk_size=100`, and a CVAE encoder with `kl_weight=10` active during training and `z = 0` at inference.

![Stage progression chart](docs/figures/fig_chart_progression.png)

| Stage | Task | Demos / Steps | Clean | Visual + Physical DR | Notes |
|---|---|---:|---:|---:|---|
| 1 | `pick_cube` | 50 ep / 40k | 10/10 (100%) | - | 1 cube to disk, 0.34 cm median XY error |
| 2 | `stack_cubes` | 150 ep / 80k | 17/20 (85%) | - | 2 cubes + random yaw; `TE=None` matches `TE=0.01` at 3x speed |
| 3 | `stack_red_3` | 200 ep / 120k | 18/20 (90%) | - | 3-cube tower; deterministic order cut median yaw error to 0.11 deg |
| 4a | `adaptive_stack` v1 | 350 ep / 160k | 24/30 (80%) | 9/30 (30%) | No DR/DART; closed-loop stopping works, collapses under DR |
| 4b | `adaptive_stack` v2 | 800 ep / 200k | 46/50 (92%) | 45/50 (90%) | DR + DART AR(1); paired 30-ep DR jumps from 30% to 96.7% |
| 5a | `sort_stack` v1 | 800 ep / 500k | 48/50 (96%) | 39/50 (78%) | 6 cubes, 2 towers, `nas=50`; 0/20 on `--swap-disks` |
| 5b | `sort_stack` v2 | 1000 ep / 600k | 38/50 (76%) | 32/50 (64%) | 50/50 disk swap + broad light DR; `--swap-disks` reaches 12/20 (60%) |

### 1. Domain Randomization, DART AR(1), and OOD Stress Tests

Evaluating `adaptive_stack` v1 under Domain Randomization dropped success from 80% to 30% on the exact same 30 layouts. Adding visual and physical DR together with DART AR(1) using `rho=0.7` and `sigma=0.7` on the 6 arm joints with the gripper untouched lifted paired DR success to 29/30, or 96.7%, and transferred well outside the training distribution.

![DR before and after](docs/figures/fig_dr_before_after.png)

![OOD robustness chart](docs/figures/fig_chart_ood_v1_v2.png)

![OOD lighting comparison](docs/figures/fig_ood_lighting.png)

Key findings across the five OOD presets:

- Strong side lighting `light_side` rose from 20% to 73%, and unseen cold lighting `light_cold` rose from 43% to 83%.
- Camera translation outside the training range under `cam_shift_ood`, shifting +/-2.2 to 3.5 cm, was the hardest visual perturbation: v1 dropped to 17%, while v2 recovered +40 percentage points to 57%.
- Doubling cube mass and halving friction under `physics_ood` caused zero drop in either model, staying at 80% in v1 and 93% in v2, since joint PD position control and the parallel gripper absorb mass variations.

### 2. Replanning Frequency on Long Horizons

In the 6-cube `sort_stack` task over a 41 s horizon, the 500k checkpoint still predicts a 100-step chunk, but shortening `n_action_steps` from 100 steps to 50 steps at evaluation time without retraining improved DR success from 12/20 to 17/20, a +25 percentage point gain, by letting the wrist camera correct alignment before release.

![Replanning frequency ablation](docs/figures/fig_sort_stack_nas.png)

### 3. Counterfactual Shortcut Test

Swapping the red and green target disks with `--swap-disks` at evaluation time dropped `sort_stack` v1 from 96% to 0/20: the model stacked red cubes onto the green disk because it had memorized workspace sides. Recording `sort_stack` v2 with 50/50 random disk swaps and broader lighting DR pushed swapped-disk success to 12/20, or 60%, and improved dark-room performance, at the expected capacity trade-off of splitting 1000 episodes across two mirrored layouts in the same 51.6M network.

![Counterfactual swap-disks test](docs/figures/fig_sort_stack_shortcut.png)

## Quick Start

### 1. Install dependencies and fetch the YAM MuJoCo model

```bash
uv sync
uv run python scripts/fetch_model.py
```

On Linux or macOS you can also run `bash scripts/0-fetch-model.sh`. This sparse-clones `i2rt_yam` from `google-deepmind/mujoco_menagerie` into `assets/menagerie/i2rt_yam` and copies the task scenes from `yam_sim/`.

### 2. Inspect a scene in the MuJoCo viewer

```bash
bash scripts/1-view.sh sort_stack
```

Supported tasks: `pick_cube`, `stack_cubes`, `stack_cubes_3`, `stack_red_3`, `adaptive_stack`, `sort_stack`.

### 3. Verify the differential-IK expert

```bash
uv run python -m yam_sim.eval_batch --mode=expert --task-name=sort_stack --num-episodes=20 --seed=0
```

### 4. Record demonstrations

Automated recording with DART AR(1), Domain Randomization, and optional 50/50 disk swapping:

```bash
TASK=sort_stack bash scripts/2-record_auto.sh <hf-user>/yam-sort-stack 1000 \
    --domain_randomization=true \
    --broad_light_dr=true \
    --random_swap_disks=true \
    --dart_noise_std=0.7 \
    --dart_noise_rho=0.7
```

Add `--dataset.push_to_hub=true` after `uv run hf auth login` to upload directly to Hugging Face Hub. For manual keyboard teleoperation, run `bash scripts/2-record.sh <hf-user>/yam-pick-cube 10`. On Linux Wayland, add your user to the `input` group once for `evdev` key capture.

### 5. Train an ACT policy

```bash
uv run lerobot-train \
    --dataset.repo_id=<hf-user>/yam-sort-stack \
    --dataset.root=outputs/datasets/yam-sort-stack \
    --policy.type=act \
    --policy.push_to_hub=false \
    --output_dir=outputs/train/act-yam-sort-stack \
    --job_name=act-yam-sort-stack \
    --batch_size=16 \
    --steps=500000 \
    --save_freq=50000
```

### 6. Evaluate a trained checkpoint

Batch evaluation with MP4 recordings and JSON metrics:

```bash
uv run python -m yam_sim.eval_batch \
    --mode=policy \
    --task-name=sort_stack \
    --policy-path=outputs/train/act-yam-sort-stack/checkpoints/last/pretrained_model \
    --num-episodes=50 \
    --duration=55 \
    --seed=1000 \
    --n-action-steps=50 \
    --domain-randomization
```

Additional evaluation flags:

- `--swap-disks`: swap red and green disk positions in `sort_stack`.
- `--stress-test=<preset>`: run one of `light_side`, `light_dark`, `light_cold`, `cam_shift_ood`, `physics_ood`.
- `--temporal-ensemble-coeff=0.01`: enable ACT temporal ensembling at inference.
- `--no-wrist-cam`: mask the wrist camera for vision ablations.
- `--display-data`: stream live observations in Rerun.

## Tests

```bash
uv run pytest -v
```

The test suite verifies MuJoCo scene loading, joint limits, deterministic `seed` and `dr_rng` decoupling, OOD stress presets, `--swap-disks`, and 6-DoF IK expert behavior across tasks.

## License

MIT License. See [LICENSE](LICENSE).

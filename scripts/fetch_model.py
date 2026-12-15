"""Fetch the i2rt_yam model from mujoco_menagerie and install the task scene next to it.

MuJoCo resolves <include> and mesh paths relative to the main XML file, so
yam_sim/scene.xml is copied into assets/menagerie/i2rt_yam/pick_cube.xml.
"""

from pathlib import Path
import shutil
import subprocess

REPO_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
MODEL_SUBDIR = "i2rt_yam"
SCENES: tuple[tuple[str, str], ...] = (
    ("scene.xml", "pick_cube.xml"),
    ("scene_stack.xml", "stack_cubes.xml"),
    ("scene_stack3.xml", "stack_cubes_3.xml"),
    ("scene_stack_red3.xml", "stack_red_3.xml"),
    ("scene_adaptive_stack.xml", "adaptive_stack.xml"),
    ("scene_sort_stack.xml", "sort_stack.xml"),
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def fetch_model() -> Path:
    root = project_root()
    menagerie_dir = root / "assets" / "menagerie"
    model_dir = menagerie_dir / MODEL_SUBDIR

    if not model_dir.is_dir():
        menagerie_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                REPO_URL,
                str(menagerie_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(menagerie_dir), "sparse-checkout", "set", MODEL_SUBDIR],
            check=True,
        )

    for src_name, dst_name in SCENES:
        src_scene = root / "yam_sim" / src_name
        dst_scene = model_dir / dst_name
        if src_scene.is_file():
            shutil.copy2(src_scene, dst_scene)

    return model_dir / SCENES[0][1]


if __name__ == "__main__":
    scene_path = fetch_model()
    print(f"Ready: {scene_path}")

"""I2RT YAM simulation plugin for LeRobot.

Load with `--robot.discover_packages_path=yam_sim`. Importing this package
registers `yam_sim` (Robot) and `yam_keyboard` (Teleoperator).
"""

from yam_sim.robot import YAMSim, YAMSimConfig
from yam_sim.teleop import YAMKeyboardConfig, YAMKeyboardTeleop

__all__ = [
    "YAMKeyboardConfig",
    "YAMKeyboardTeleop",
    "YAMSim",
    "YAMSimConfig",
]

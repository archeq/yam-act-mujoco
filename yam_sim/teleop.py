"""Keyboard teleoperation for the 6-DoF YAM arm and linear_4310 gripper.

Keys n, r, q, Esc and arrow keys are left free for lerobot-record episode controls.
"""

from dataclasses import dataclass

import numpy as np
from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators import TeleoperatorConfig
from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.utils.decorators import check_if_not_connected

from yam_sim.robot import ACTUATORS, clip_q, q_start_array, q_to_dict

# Key -> (actuator name, sign).
KEYS: dict[str, tuple[str, int]] = {
    "a": ("joint1", 1),
    "d": ("joint1", -1),
    "w": ("joint2", 1),
    "s": ("joint2", -1),
    "e": ("joint3", 1),
    "c": ("joint3", -1),
    "t": ("joint4", 1),
    "g": ("joint4", -1),
    "f": ("joint5", 1),
    "h": ("joint5", -1),
    "y": ("joint6", 1),
    "u": ("joint6", -1),
    "o": ("gripper", 1),
    "p": ("gripper", -1),
}
RESET_KEY = "x"


@TeleoperatorConfig.register_subclass("yam_keyboard")
@dataclass
class YAMKeyboardConfig(KeyboardTeleopConfig):
    # Normalized units per tick; at 30 Hz, 1.5 sweeps full range in ~4.5 s.
    step: float = 1.5


class YAMKeyboardTeleop(KeyboardTeleop):
    config_class = YAMKeyboardConfig
    name = "yam_keyboard"
    config: YAMKeyboardConfig

    def __init__(self, config: YAMKeyboardConfig):
        super().__init__(config)
        self.config = config
        self.target = q_start_array()

    def _reset_action(self) -> RobotAction:
        self.target = q_start_array()
        return {**q_to_dict(self.target), "reset": 1.0}

    @property
    def action_features(self) -> dict:
        return {
            "dtype": "float32",
            "shape": (len(ACTUATORS),),
            "names": {name: idx for idx, name in enumerate(ACTUATORS)},
        }

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        self._drain_pressed_keys()
        pressed_keys = {key for key, held in self.current_pressed.items() if held}
        if RESET_KEY in pressed_keys:
            return self._reset_action()

        updated = self.target.copy()
        for key, (actuator, direction) in KEYS.items():
            if key in pressed_keys:
                updated[ACTUATORS.index(actuator)] += direction * self.config.step
        self.target = clip_q(updated)
        return q_to_dict(self.target)

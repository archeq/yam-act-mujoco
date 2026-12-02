"""Keyboard teleoperation for the 6-DoF YAM arm and linear_4310 gripper.

Keys n, r, q, Esc and arrow keys are left free for lerobot-record episode controls.

Two keyboard backends are supported:
- pynput (LeRobot default): works on X11, macOS, and Windows.
- evdev: reads /dev/input directly. Used automatically when pynput cannot capture
  keys (e.g. Wayland on Fedora GNOME/KDE). Requires membership in the `input`
  group (`sudo usermod -aG input $USER` + re-login).
  Set `YAM_KEYBOARD_BACKEND=evdev` or `pynput` to override auto-detection.
"""

from dataclasses import dataclass
import logging
import os
import queue
import select
import threading

import numpy as np
from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators import TeleoperatorConfig
from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.utils.decorators import check_if_not_connected
from lerobot.utils.keyboard_input import pynput_can_capture

from yam_sim.robot import ACTUATORS, clip_q, q_start_array, q_to_dict

logger = logging.getLogger(__name__)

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


class EvdevKeyListener:
    """Read key presses and releases from all keyboards in /dev/input on a background thread.

    Enqueues `(key, is_pressed)` tuples matching KeyboardTeleop's pynput callbacks.
    Uses physical key codes (KEY_A -> "a"), independent of keyboard layout.
    """

    def __init__(self, event_queue: queue.Queue):
        import evdev

        self.evdev = evdev
        self.queue = event_queue
        self.code_to_char = {
            evdev.ecodes.ecodes[f"KEY_{char.upper()}"]: char
            for char in "abcdefghijklmnopqrstuvwxyz"
        }
        self.devices = self._find_keyboards()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="evdev-keyboard")

    def _find_keyboards(self) -> list:
        ecodes = self.evdev.ecodes
        keyboards = []
        for path in self.evdev.list_devices():
            try:
                device = self.evdev.InputDevice(path)
            except OSError:
                continue
            keys = device.capabilities().get(ecodes.EV_KEY, [])
            if ecodes.KEY_A in keys and ecodes.KEY_Z in keys:
                keyboards.append(device)
            else:
                device.close()
        if not keyboards:
            raise RuntimeError(
                "No readable keyboard in /dev/input. Add yourself to the input group and log in again:\n"
                "    sudo usermod -aG input $USER\n"
                "Check with `groups` that the list includes `input`."
            )
        logger.info("evdev keyboards: %s", ", ".join(f"{d.name} ({d.path})" for d in keyboards))
        return keyboards

    def start(self) -> None:
        self.thread.start()

    def is_alive(self) -> bool:
        return self.thread.is_alive()

    def stop(self) -> None:
        self._stop.set()
        self.thread.join(timeout=1.0)
        for device in self.devices:
            device.close()

    def _run(self) -> None:
        by_fd = {device.fd: device for device in self.devices}
        while not self._stop.is_set():
            ready, _, _ = select.select(list(by_fd), [], [], 0.1)
            for fd in ready:
                try:
                    events = list(by_fd[fd].read())
                except (BlockingIOError, OSError):
                    continue
                for event in events:
                    if event.type == self.evdev.ecodes.EV_KEY and event.code in self.code_to_char:
                        # value: 0 = release, 1 = press, 2 = auto-repeat
                        self.queue.put((self.code_to_char[event.code], event.value != 0))


def _use_evdev() -> bool:
    backend = os.environ.get("YAM_KEYBOARD_BACKEND", "").strip().lower()
    if backend in ("evdev", "pynput"):
        return backend == "evdev"
    return not pynput_can_capture()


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
        self.evdev_listener: EvdevKeyListener | None = None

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

    @property
    def is_connected(self) -> bool:
        if self.evdev_listener is not None:
            return self.evdev_listener.is_alive()
        return super().is_connected

    def connect(self, calibrate: bool = True) -> None:
        if _use_evdev():
            logger.info("pynput cannot capture keys here (Wayland?). Reading the keyboard with evdev.")
            self.evdev_listener = EvdevKeyListener(self.event_queue)
            self.evdev_listener.start()
        else:
            super().connect(calibrate=calibrate)

    def disconnect(self) -> None:
        if self.evdev_listener is not None:
            self.evdev_listener.stop()
            self.evdev_listener = None
        elif self.listener is not None:
            self.listener.stop()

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

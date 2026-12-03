"""Let robomimic 0.3.0 run on robosuite 1.4 with the official mujoco bindings.

robomimic 0.3.0 imports mujoco_py at module level, and imports egl_probe whenever an offscreen
renderer is requested. Neither is needed with robosuite 1.4; importing this module first
registers stand-ins for whichever of the two is not installed.
"""

import sys
import types

try:
    import mujoco_py  # noqa: F401
except ImportError:
    _mujoco_py = types.ModuleType("mujoco_py")
    _mujoco_py.builder = types.SimpleNamespace(MujocoException=Exception)
    sys.modules["mujoco_py"] = _mujoco_py

try:
    import egl_probe  # noqa: F401
except ImportError:
    _egl_probe = types.ModuleType("egl_probe")
    _egl_probe.get_available_devices = lambda: []
    sys.modules["egl_probe"] = _egl_probe

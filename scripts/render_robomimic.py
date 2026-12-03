"""Render robomimic demonstrations to images (robomimic's dataset_states_to_obs, mujoco_py-free).

    python scripts/render_robomimic.py --done_mode 2 \
        --dataset data/robomimic/square/ph/demo_v141.hdf5 --output_name image_84.hdf5 \
        --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84
"""

import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anyh.robomimic_compat  # noqa: E402,F401

runpy.run_module("robomimic.scripts.dataset_states_to_obs", run_name="__main__")

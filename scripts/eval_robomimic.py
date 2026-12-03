"""Roll out an AnyH checkpoint in robomimic at any execution horizon.

    # one model, any integer horizon in [2, H_max], including horizons never trained
    python scripts/eval_robomimic.py --ckpt outputs/square/epoch_0300.pt --h 8
    python scripts/eval_robomimic.py --ckpt outputs/square/epoch_0300.pt --h 11

    # emulated inference delay of L control steps; the latency dial picks h = ceil(2L + 2)
    python scripts/eval_robomimic.py --ckpt outputs/square/epoch_0300.pt --latency 4 --controller dial
"""

import argparse
import json
import os
import sys
from collections import deque

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anyh.checkpoint import load_policy  # noqa: E402
from anyh.deploy import AsyncChunkQueue, LatencyDial  # noqa: E402


def make_env(cfg):
    import anyh.robomimic_compat  # noqa: F401
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils

    cams = list(cfg.task.cameras)
    ObsUtils.initialize_obs_utils_with_obs_specs(
        {"obs": {"low_dim": list(cfg.task.state_keys), "rgb": [f"{k}_image" for k in cams]}}
    )
    meta = FileUtils.get_env_metadata_from_dataset(dataset_path=cfg.task.hdf5)
    kw = meta["env_kwargs"]
    kw["camera_names"] = cams
    kw["camera_heights"] = kw["camera_widths"] = int(cfg.task.image_size)
    kw["camera_depths"] = False
    return EnvUtils.create_env_from_metadata(env_meta=meta, render=False, render_offscreen=True, use_image_obs=True)


def to_frame(obs, cfg):
    frame = {"state": np.concatenate([np.asarray(obs[k], np.float32).reshape(-1) for k in cfg.task.state_keys])}
    for k in cfg.task.cameras:
        img = np.asarray(obs[f"{k}_image"])
        if img.shape[-1] == 3:  # HWC -> CHW
            img = img.transpose(2, 0, 1)
        frame[k] = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img.astype(np.float32)
    return frame


def hold(last):
    """Zero end-effector motion, keep the gripper command (one gripper dim per 7-D arm)."""
    a = np.zeros_like(last)
    a[6::7] = last[6::7]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--h", type=int, default=8, help="execution horizon for --controller fixed")
    ap.add_argument("--controller", choices=["fixed", "dial"], default="fixed")
    ap.add_argument("--latency", type=int, default=0, help="emulated inference delay in control steps")
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    policy, cfg = load_policy(args.ckpt, args.device)
    env = make_env(cfg)
    max_steps = args.max_steps or int(cfg.task.max_steps)
    dial = LatencyDial(H_max=policy.H_max)
    n_obs = policy.n_obs_steps

    results = []
    for ep in range(args.n_episodes):
        np.random.seed(args.seed + ep)
        obs = env.reset()
        frame = to_frame(obs, cfg)
        history = deque([frame] * n_obs, maxlen=n_obs)
        executor = AsyncChunkQueue(args.latency, hold)
        success, horizons = False, []
        for _ in range(max_steps):
            if executor.needs_request():
                h = args.h if args.controller == "fixed" else dial(args.latency)
                batch = {k: torch.from_numpy(np.stack([f[k] for f in history]))[None].to(args.device) for k in frame}
                chunk = policy.predict_action(batch, h)[0].cpu().numpy()
                executor.submit(chunk)
                horizons.append(h)
            obs, _, done, _ = env.step(executor.pop())
            frame = to_frame(obs, cfg)
            history.append(frame)
            if env.is_success()["task"]:
                success = True
                break
            if done:
                break
        results.append({"episode": ep, "success": success, "stalls": executor.stalls,
                        "mean_h": float(np.mean(horizons))})
        print(f"episode {ep:3d}  success {int(success)}  stalls {executor.stalls}  h {np.mean(horizons):.1f}", flush=True)

    sr = float(np.mean([r["success"] for r in results]))
    print(f"success rate {sr:.3f} over {len(results)} episodes")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"ckpt": args.ckpt, "controller": args.controller, "h": args.h, "latency": args.latency,
                       "success_rate": sr, "episodes": results}, f, indent=1)


if __name__ == "__main__":
    main()

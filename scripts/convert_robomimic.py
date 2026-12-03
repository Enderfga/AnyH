"""Convert a robomimic image hdf5 into the zarr layout read by anyh/data.py.

First render the image dataset with robomimic (84x84, the cameras the policy uses):

    python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
        --dataset data/robomimic/square/ph/demo_v141.hdf5 --output_name image_84.hdf5 \
        --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84

then

    python scripts/convert_robomimic.py --hdf5 data/robomimic/square/ph/image_84.hdf5 \
        --out data/square_ph_84.zarr --cameras agentview robot0_eye_in_hand \
        --state_keys robot0_eef_pos robot0_eef_quat
"""

import argparse

import h5py
import numpy as np
import zarr
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", nargs="+", default=["agentview", "robot0_eye_in_hand"])
    ap.add_argument("--state_keys", nargs="+", default=["robot0_eef_pos", "robot0_eef_quat"])
    ap.add_argument("--max_demos", type=int, default=None)
    args = ap.parse_args()

    with h5py.File(args.hdf5, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))[: args.max_demos]
        images = {k: [] for k in args.cameras}
        states, actions, ends = [], [], []
        total = 0
        for d in tqdm(demos, desc="demos"):
            g = f["data"][d]
            for k in args.cameras:
                img = g["obs"][f"{k}_image"][:]  # (T, H, W, 3) uint8
                images[k].append(np.ascontiguousarray(img.transpose(0, 3, 1, 2)))
            states.append(np.concatenate([g["obs"][k][:] for k in args.state_keys], axis=-1).astype(np.float32))
            actions.append(g["actions"][:].astype(np.float32))
            total += len(actions[-1])
            ends.append(total)

    root = zarr.open(args.out, mode="w")
    data = root.create_group("data")
    for k in args.cameras:
        arr = np.concatenate(images[k])
        data.create_dataset(f"rgb_{k}", data=arr, chunks=(256,) + arr.shape[1:])
    data.create_dataset("state", data=np.concatenate(states))
    data.create_dataset("action", data=np.concatenate(actions))
    root.create_group("meta").create_dataset("episode_ends", data=np.asarray(ends, dtype=np.int64))
    root.attrs.update({"cameras": list(args.cameras), "state_keys": list(args.state_keys)})
    print(f"{len(demos)} demos, {total} steps -> {args.out}")


if __name__ == "__main__":
    main()

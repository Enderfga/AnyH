"""Demonstration sequences from a zarr file written by scripts/convert_robomimic.py.

Layout:
    data/rgb_<camera>  (N, 3, H, W) uint8
    data/state         (N, D)       float32  proprioception
    data/action        (N, A)       float32
    meta/episode_ends  (E,)         int64    cumulative episode lengths

Each sample is a window of n_obs_steps + H_max - 1 steps: the first n_obs_steps frames are the
observation history, and the H_max actions starting at the last observed step are the future.
Windows may start up to pad_before steps before an episode and end up to pad_after steps past
it; out-of-episode steps repeat the nearest in-episode frame.
"""

from typing import Dict, Iterator, Sequence

import numpy as np
import torch
import zarr

from anyh.normalizer import FieldNormalizer, Normalizer


class SequenceDataset:
    def __init__(
        self,
        zarr_path: str,
        cameras: Sequence[str],
        n_obs_steps: int,
        H_max: int,
        pad_after: int = 7,
        val_ratio: float = 0.02,
        seed: int = 42,
    ):
        root = zarr.open(zarr_path, mode="r")
        self.cameras = sorted(cameras)
        self.images = {k: root[f"data/rgb_{k}"][:] for k in self.cameras}
        self.state = root["data/state"][:].astype(np.float32)
        self.action = root["data/action"][:].astype(np.float32)
        ends = root["meta/episode_ends"][:].astype(np.int64)
        starts = np.concatenate([[0], ends[:-1]])

        self.n_obs_steps, self.H_max = int(n_obs_steps), int(H_max)
        self.seq_len = self.n_obs_steps + self.H_max - 1
        pad_before = self.n_obs_steps - 1

        # hold out a few episodes, as in the original trainer
        rng = np.random.default_rng(seed)
        n_val = min(max(1, round(len(ends) * val_ratio)), len(ends) - 1) if val_ratio > 0 else 0
        val = np.zeros(len(ends), dtype=bool)
        val[rng.choice(len(ends), size=n_val, replace=False)] = True
        self.train_episodes = np.flatnonzero(~val)

        # one entry per window: (episode start, episode end, window start relative to the episode)
        windows = []
        for e in self.train_episodes:
            length = ends[e] - starts[e]
            for s in range(-pad_before, length - self.seq_len + pad_after + 1):
                windows.append((starts[e], ends[e], s))
        self.windows = np.asarray(windows, dtype=np.int64)
        self.offsets = np.arange(self.seq_len, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.windows)

    def get_normalizer(self) -> Normalizer:
        norm = Normalizer()
        norm["action"] = FieldNormalizer.fit(self.action)
        norm["state"] = FieldNormalizer.fit(self.state)
        for k in self.cameras:
            norm[k] = FieldNormalizer.image()
        return norm

    def gather(self, idx: np.ndarray) -> Dict[str, np.ndarray]:
        ep_start, ep_end, rel = self.windows[idx].T
        t = rel[:, None] + self.offsets[None, :]                       # (B, seq_len) episode time
        t = np.clip(t, 0, (ep_end - ep_start)[:, None] - 1) + ep_start[:, None]
        t_obs = t[:, : self.n_obs_steps]
        batch = {"action": self.action[t], "state": self.state[t_obs]}
        for k in self.cameras:
            batch[k] = self.images[k][t_obs]
        return batch

    def batches(self, batch_size: int, steps: int, rng: np.random.Generator) -> Iterator[Dict[str, np.ndarray]]:
        """At most `steps` batches from one shuffled pass over the windows (drop_last)."""
        perm = rng.permutation(len(self))
        n = min(steps, len(perm) // batch_size)
        for i in range(n):
            yield self.gather(perm[i * batch_size : (i + 1) * batch_size])


def to_torch(batch: Dict[str, np.ndarray], cameras: Sequence[str], device) -> Dict:
    obs = {"state": torch.from_numpy(batch["state"]).to(device)}
    for k in cameras:
        obs[k] = torch.from_numpy(batch[k]).to(device).float() / 255.0
    return {"obs": obs, "action": torch.from_numpy(batch["action"]).to(device)}
